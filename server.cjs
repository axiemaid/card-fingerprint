const express = require('express');
const path = require('path');
const fs = require('fs');
const multer = require('multer');
const { exec } = require('child_process');

const app = express();
const PORT = 3066;
const ROOT = __dirname;
const OUTPUT = path.join(ROOT, 'output');
const INBOX = path.join(ROOT, 'inbox');
fs.mkdirSync(OUTPUT, { recursive: true });
fs.mkdirSync(INBOX, { recursive: true });

app.use(express.json());
app.use(express.static(path.join(ROOT, 'static')));
app.use('/img', express.static(OUTPUT));
const upload = multer({ dest: INBOX });

app.get('/api/results', (req, res) => {
  const results = [];
  if (fs.existsSync(OUTPUT)) {
    for (const f of fs.readdirSync(OUTPUT)) {
      if (f.endsWith('-result.json')) {
        try { results.push(JSON.parse(fs.readFileSync(path.join(OUTPUT, f), 'utf8'))); }
        catch (e) {}
      }
    }
  }
  res.json(results);
});

app.get('/api/compare', (req, res) => {
  const rp = path.join(OUTPUT, 'comparison.json');
  res.sendFile(rp, (err) => {
    if (err) res.json({ angles: {}, pairs: [], count: 0 });
  });
});

app.post('/api/process-all', (req, res) => {
  exec('python3 pipeline.py', { cwd: ROOT, timeout: 300000 }, (err, stdout, stderr) => {
    res.json({ success: !err, output: (stdout || '').substring(0, 8000), error: err?.message });
  });
});

app.post('/api/upload', upload.array('images', 20), (req, res) => {
  res.json({ success: true, count: req.files.length });
});

app.listen(PORT, () => console.log(`Card Fingerprint: http://localhost:${PORT}`));
