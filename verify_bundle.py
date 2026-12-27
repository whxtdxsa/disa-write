from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
manifest=json.loads((root/'sha256.json').read_text(encoding='utf8'))
for name,expected in manifest.items():
    with (root/name).open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
            raise SystemExit('Invalid file: '+name+' - extract a fresh copy.')
print('PASS SHA256',len(manifest),'files')
