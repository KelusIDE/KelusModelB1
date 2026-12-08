import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
import unicodedata

import numpy as np
import pyarrow.parquet as pq

from kelus.tokenizer import conversation, from_dict
from kelus.rust_tokenizer import accelerated


LANGUAGES = {'en': 'English', 'ko': 'Korean', 'ja': 'Japanese', 'zh-Hans': 'Simplified Chinese',
             'es': 'Spanish', 'fr': 'French', 'de': 'German', 'pt': 'Portuguese'}
AYA = {'eng': 'en', 'kor': 'ko', 'jpn': 'ja', 'zho': 'zh-Hans', 'spa': 'es', 'fra': 'fr', 'deu': 'de', 'por': 'pt'}
OASST = {'en': 'en', 'ko': 'ko', 'ja': 'ja', 'zh': 'zh-Hans', 'es': 'es', 'fr': 'fr', 'de': 'de', 'pt-BR': 'pt'}
PROBES = {
    'en': ['Write a short paragraph about a rainy walk in a park.', 'I have two apples and buy three more. How many apples do I have?'],
    'ko': ['비 오는 날 공원을 산책하는 모습을 짧은 문단으로 써 주세요.', '사과 두 개가 있는데 세 개를 더 샀어요. 모두 몇 개인가요?'],
    'ja': ['雨の日に公園を散歩する様子を短い段落で書いてください。', 'りんごが二つあり、さらに三つ買いました。全部でいくつですか？'],
    'zh-Hans': ['请用一个简短的段落描写雨天在公园散步的情景。', '我有两个苹果，又买了三个。现在一共有几个苹果？'],
    'es': ['Escribe un párrafo breve sobre un paseo por un parque bajo la lluvia.', 'Tengo dos manzanas y compro otras tres. ¿Cuántas manzanas tengo?'],
    'fr': ['Écris un court paragraphe sur une promenade dans un parc sous la pluie.', "J’ai deux pommes et j’en achète trois autres. Combien de pommes ai-je ?"],
    'de': ['Schreibe einen kurzen Absatz über einen Spaziergang im Park bei Regen.', 'Ich habe zwei Äpfel und kaufe drei weitere. Wie viele Äpfel habe ich?'],
    'pt': ['Escreva um parágrafo curto sobre um passeio no parque em um dia de chuva.', 'Tenho duas maçãs e compro mais três. Quantas maçãs tenho agora?'],
}


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def assign_splits(rows, seed=812):
    parents = list(range(len(rows)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        keys = [('family', row['family'])]
        for message in row['messages']:
            text = normalized(message['content'])
            if message['role'] == 'user' or len(text) >= 80:
                keys.append((message['role'], text))
        for key in keys:
            if key in seen:
                parents[root(i)] = root(seen[key])
            else:
                seen[key] = i
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[root(i)].append(i)
    order = list(groups)
    random.Random(seed).shuffle(order)
    counts = Counter(row['language'] for row in rows)
    quota = {lang: max(2, min(16, count // 10)) for lang, count in counts.items()}
    selected = {'validation': Counter(), 'test': Counter()}
    for group in order:
        members = groups[group]
        languages = {rows[i]['language'] for i in members}
        split = 'train'
        for candidate in ('validation', 'test'):
            if any(selected[candidate][lang] < quota[lang] for lang in languages):
                split = candidate
                selected[split].update(rows[i]['language'] for i in members)
                break
        for i in members:
            rows[i]['split'] = split
            rows[i]['split_group'] = str(group)
    return rows


def sources(source_dir, oasst_path):
    table = pq.read_table(source_dir / 'aya-train.parquet')
    for i, row in enumerate(table.to_pylist()):
        language = AYA.get(row['language_code'])
        if not language or row['annotation_type'] != 'original-annotations':
            continue
        if row['language_code'] == 'zho' and 'Simplified' not in row['language']:
            continue
        yield {'family': f'aya:{i}', 'language': language, 'source': 'CohereLabs/aya_dataset',
               'license': 'Apache-2.0', 'messages': [{'role': 'user', 'content': row['inputs']},
                                                  {'role': 'assistant', 'content': row['targets']}]}
    with gzip.open(oasst_path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            prompt = json.loads(line)['prompt']
            language = OASST.get(prompt['lang'])
            if not language:
                continue
            emitted = 0

            def walk(node, messages):
                nonlocal emitted
                if emitted >= 4 or node.get('deleted') or node.get('synthetic') or OASST.get(node.get('lang')) != language:
                    return
                role = 'user' if node['role'] == 'prompter' else 'assistant'
                if role == 'assistant' and (node.get('rank') != 0 or node.get('review_result') is not True):
                    return
                current = messages + [{'role': role, 'content': node['text']}]
                if role == 'assistant':
                    emitted += 1
                    yield {'family': f"oasst2:{prompt['message_id']}", 'language': language,
                           'source': 'OpenAssistant/oasst2', 'license': 'Apache-2.0', 'messages': current}
                if len(current) < 6:
                    for child in node.get('replies', []):
                        yield from walk(child, current)
            yield from walk(prompt, [])


def build(source_dir, oasst_path, checkpoint, out):
    if out.exists():
        raise ValueError(f'{out} already exists; choose a new dataset version')
    with np.load(checkpoint) as archive:
        header = json.loads(str(archive['header']))
    encoder = accelerated(from_dict(header['tokenizer']))
    context = header['config']['context']
    excluded = {normalized(prompt) for prompts in PROBES.values() for prompt in prompts}
    rows, seen, rejected = [], set(), Counter()
    for row in sources(source_dir, oasst_path):
        messages = row['messages']
        texts = [message['content'] for message in messages]
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            rejected['empty'] += 1
            continue
        if any(normalized(message['content']) in excluded for message in messages if message['role'] == 'user'):
            rejected['probe_overlap'] += 1
            continue
        if sum(map(len, texts)) > 6000 or any('\ufffd' in text or '\x00' in text for text in texts):
            rejected['length_or_encoding'] += 1
            continue
        if any('```' in text or '<script' in text.lower() for text in texts):
            rejected['coding_task'] += 1
            continue
        tokens, _ = conversation(messages, tokenizer=encoder)
        if len(tokens) - 1 > context:
            rejected['over_context'] += 1
            continue
        key = tuple(tokens)
        if key in seen:
            rejected['duplicate'] += 1
            continue
        seen.add(key)
        row['tokens'] = len(tokens)
        rows.append(row)
    assign_splits(rows)
    counts = {split: dict(Counter(row['language'] for row in rows if row['split'] == split))
              for split in ('train', 'validation', 'test')}
    if any(counts[split].get(lang, 0) < (20 if split == 'train' else 2) for split in counts for lang in LANGUAGES):
        raise ValueError(f'Insufficient language coverage: {counts}')
    out.mkdir(parents=True)
    for name, split in [('instruction.jsonl', None), ('heldout.jsonl', 'test')]:
        subset = [row for row in rows if (row['split'] != 'test' if split is None else row['split'] == split)]
        (out / name).write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in subset), encoding='utf-8')
    probes = [{'language': lang, 'messages': [{'role': 'user', 'content': prompt}],
               'task': 'paragraph' if i == 0 else 'arithmetic', 'answer_number': None if i == 0 else 5}
              for lang, prompts in PROBES.items() for i, prompt in enumerate(prompts)]
    (out / 'probes.json').write_text(json.dumps(probes, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    report = {'languages': LANGUAGES, 'counts': counts, 'rejected': dict(rejected), 'context': context,
              'tokenizer': header['tokenizer']['kind'], 'vocab_size': header['config']['vocab_size'],
              'parent_checkpoint': str(checkpoint), 'parent_sha256': digest(checkpoint),
              'source_sha256': {str(path): digest(path) for path in [source_dir / 'aya-train.parquet', oasst_path]},
              'aya_revision': 'f9ea04583f02a8f86404ff6c58bf75fe637df8a2',
              'instruction_sha256': digest(out / 'instruction.jsonl'), 'heldout_sha256': digest(out / 'heldout.jsonl'),
              'split_policy': 'Shared source family, normalized prompts, and identical answers of at least 80 characters stay together.',
              'limitations': 'Source language labels are not independently verified. No manual fluency review. OASST2 Chinese may contain mixed scripts. Current splits are disjoint; parent pretraining exposure is unknown.'}
    (out / 'manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (out / 'ATTRIBUTION.md').write_text(
        'Multilingual instruction data\n\n'
        '- Aya, Cohere For AI: https://huggingface.co/datasets/CohereLabs/aya_dataset (Apache-2.0). Original annotations only.\n'
        '- OpenAssistant OASST2: https://huggingface.co/datasets/OpenAssistant/oasst2 (Apache-2.0). Nondeleted, nonsynthetic, accepted rank-zero assistant replies.\n\n'
        'Filtered for complete conversations fitting the existing Kani tokenizer and context. This is automated curation, not a manual quality certification.\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-dir', type=Path, default=Path('data/multilingual-chat-sources'))
    parser.add_argument('--oasst', type=Path, default=Path('data/everyday-sources/2023-11-05_oasst2_ready.trees.jsonl.gz'))
    parser.add_argument('--checkpoint', type=Path, default=Path('checkpoints/kani-otter-4-12-release.npz'))
    parser.add_argument('--out', type=Path, default=Path('data/kani-multilingual-8-v1'))
    args = parser.parse_args()
    result = build(args.source_dir, args.oasst, args.checkpoint, args.out)
    print(json.dumps({'counts': result['counts'], 'rejected': result['rejected']}, ensure_ascii=False))
