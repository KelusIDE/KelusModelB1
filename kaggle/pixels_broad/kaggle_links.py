"""Signed download links for the Kani Aspectus picture parts in Kaggle kernel outputs, as JSON on stdout, for
modal_pixels.py fetch. Uses this computer's Kaggle credentials (KAGGLE_API_TOKEN); the links expire after a while and
carry no token. Needs only the kaggle package (not modal)."""
import json
import sys

from kaggle.api.kaggle_api_extended import ApiListKernelSessionOutputRequest, KaggleApi

PARTS = {  # Kaggle kernel -> picture parts used for drawing (same as modal_pixels.py)
    'hashtagpro/kani-aspectus-data': ('coco', 'docci'),
    'hashtagpro/kani-aspectus-megalith1': ('megalith1',),
    'hashtagpro/kani-aspectus-megalith2': ('megalith2',),
    'hashtagpro/kani-aspectus-pd12m2': ('pd12m2',),
}


def main():
    api = KaggleApi()
    api.authenticate()
    links = {}
    with api.build_kaggle_client() as client:
        for kernel, parts in PARTS.items():
            token = None
            while True:
                request = ApiListKernelSessionOutputRequest()
                request.user_name, request.kernel_slug = kernel.split('/')
                request.page_size = 200
                if token:
                    request.page_token = token
                response = client.kernels.kernels_api_client.list_kernel_session_output(request)
                for item in response.files:
                    bits = item.file_name.split('/')
                    if len(bits) == 3 and bits[0] == 'aspectus-data' and bits[1] in parts:
                        links[item.file_name] = item.url
                token = response.next_page_token
                if not token:
                    break
    found = {name.split('/')[1] for name in links if name.endswith('/index.jsonl')}
    missing = {p for parts in PARTS.values() for p in parts} - found
    if missing:
        raise SystemExit(f'No index.jsonl for {sorted(missing)} in the Kaggle outputs')
    print(f'{len(links)} files', file=sys.stderr)
    json.dump(links, sys.stdout)


if __name__ == '__main__':
    main()
