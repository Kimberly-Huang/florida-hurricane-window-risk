import { cp, mkdir, readFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
const manifest = JSON.parse(await readFile('public/assets/manifest.json', 'utf8'));
for (const [name, file] of Object.entries(manifest.files)) {
  const bytes = await readFile(`public/assets/${name}`);
  if (bytes.length !== file.bytes || createHash('sha256').update(bytes).digest('hex') !== file.sha256) {
    throw new Error(`Export integrity failed: ${name}`);
  }
}
await mkdir('dist', { recursive: true });
await cp('public', 'dist', { recursive: true });
console.log('Built static site; all model and data checksums verified.');
