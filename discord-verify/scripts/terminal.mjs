export async function secret(text) {
  if (!process.stdin.isTTY) throw new Error('Use an interactive terminal for hidden input, or set DISCORD_BOT_TOKEN when registering commands.');
  process.stdin.setRawMode(true);
  process.stdin.resume();
  return new Promise((done, reject) => {
    let value = '', escape = '';
    function finish(error) {
      process.stdin.removeListener('data', receive);
      process.stdin.setRawMode(false);
      process.stdin.pause();
      process.stdout.write('\n');
      if (error) reject(error); else done(value.trim());
    }
    function receive(data) {
      for (const char of data.toString()) {
        if (char === '\u0003') { finish(new Error('Cancelled.')); return; }
        if (escape) {
          escape += char;
          if (!/^\u001b\[[0-9;]*$/.test(escape)) escape = '';
          continue;
        }
        if (char === '\u001b') { escape = char; continue; }
        if (char === '\r' || char === '\n') { finish(); return; }
        if (char === '\u007f' || char === '\b') value = value.slice(0, -1);
        else if (char.charCodeAt(0) >= 32) value += char;
      }
    }
    process.stdin.on('data', receive);
    process.stdout.write(text);
  });
}
