// Slash commands as Discord's JSON (registered by scripts/register.mjs for one server).
const SUBCOMMAND = 1, STRING = 3, INTEGER = 4, BOOLEAN = 5, USER = 6;
const STAFF = '(owner and co-owner only)';

export const COMMANDS = [
  {
    name: 'playlist', description: 'The server music playlist',
    options: [
      { type: SUBCOMMAND, name: 'show', description: 'Show the playlist',
        options: [{ type: INTEGER, name: 'page', description: 'Page number', min_value: 1 }] },
      { type: SUBCOMMAND, name: 'play', description: 'Post one song with its player',
        options: [{ type: INTEGER, name: 'number', description: 'Its number in /playlist show', required: true, min_value: 1 }] },
      { type: SUBCOMMAND, name: 'random', description: 'Post a random song from the playlist' },
      { type: SUBCOMMAND, name: 'restock', description: `Add music links ${STAFF}`,
        options: [
          { type: STRING, name: 'links', description: 'One or more links, separated by spaces', required: true, max_length: 4000 },
          { type: STRING, name: 'title', description: 'Song name (when adding one link)', max_length: 80 },
        ] },
      { type: SUBCOMMAND, name: 'remove', description: `Remove a song by its number ${STAFF}`,
        options: [{ type: INTEGER, name: 'number', description: 'Its number in /playlist show', required: true, min_value: 1 }] },
      { type: SUBCOMMAND, name: 'clear', description: `Remove every song ${STAFF}`,
        options: [{ type: BOOLEAN, name: 'confirm', description: 'Yes, empty the whole playlist', required: true }] },
    ],
  },
  { name: 'xp', description: 'Show XP and level', options: [{ type: USER, name: 'member', description: 'Whose XP (default: yours)' }] },
  { name: 'leaderboard', description: 'The 10 members with the most XP' },
  { name: '8ball', description: 'Ask the magic 8-ball',
    options: [{ type: STRING, name: 'question', description: 'A yes or no question', required: true, max_length: 200 }] },
  { name: 'coinflip', description: 'Heads or tails' },
  { name: 'roll', description: 'Roll dice, like 2d6 or d20+3',
    options: [{ type: STRING, name: 'dice', description: 'Which dice (default 1d6)', max_length: 20 }] },
  { name: 'rps', description: 'Rock, paper, scissors against the bot',
    options: [{ type: STRING, name: 'choice', description: 'Your move', required: true,
      choices: [{ name: 'Rock', value: 'rock' }, { name: 'Paper', value: 'paper' }, { name: 'Scissors', value: 'scissors' }] }] },
  { name: 'choose', description: 'Let the bot pick for you',
    options: [{ type: STRING, name: 'options', description: 'Things to pick from, separated by commas', required: true, max_length: 500 }] },
  { name: 'ship', description: 'How well do two members match?',
    options: [
      { type: USER, name: 'first', description: 'First member', required: true },
      { type: USER, name: 'second', description: 'Second member (default: you)' },
    ] },
  { name: 'rate', description: 'The bot rates anything out of 10',
    options: [{ type: STRING, name: 'thing', description: 'What to rate', required: true, max_length: 100 }] },
  { name: 'joke', description: 'A random joke' },
  { name: 'fact', description: 'A random fun fact' },
  { name: 'trivia', description: 'A quick trivia question: first right answer wins' },
  { name: 'hug', description: 'Hug someone', options: [{ type: USER, name: 'member', description: 'Who to hug', required: true }] },
  { name: 'highfive', description: 'High-five someone', options: [{ type: USER, name: 'member', description: 'Who to high-five', required: true }] },
  { name: 'poll', description: 'Start a poll',
    options: [
      { type: STRING, name: 'question', description: 'The question', required: true, max_length: 300 },
      { type: STRING, name: 'answers', description: 'Answers separated by commas (2 to 10)', required: true, max_length: 600 },
      { type: INTEGER, name: 'hours', description: 'How long it stays open (default 24)', min_value: 1, max_value: 168 },
    ] },
  { name: 'avatar', description: "Show someone's profile picture", options: [{ type: USER, name: 'member', description: 'Whose (default: yours)' }] },
  { name: 'help', description: 'Everything this bot can do' },
];

export const HELP = [
  '**🎵 Music**',
  '`/playlist show` · `/playlist play` · `/playlist random` — the server playlist, with players',
  '`/playlist restock` · `/playlist remove` · `/playlist clear` — owner and co-owner only',
  '',
  '**⭐ XP**',
  '`!xp` or `/xp` — your level (or `!xp @someone`) · `!top` or `/leaderboard` — top 10',
  'Chatting earns 15-25 XP, once a minute.',
  '',
  '**🎲 Fun**',
  '`/8ball` `/coinflip` `/roll` `/rps` `/choose` `/ship` `/rate` `/joke` `/fact` `/trivia` `/hug` `/highfive` `/poll` `/avatar`',
  '',
  '**🛡️ No spam**',
  'Sending the same kind of message 3 times in 30 seconds (or one word over and over) means a 1-minute timeout.',
].join('\n');
