"""Two synthetic PCs. Never use the real handwriting dataset or contact the server."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

import paths


class BackupTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a, self.b, self.folder = [self.root/name for name in ('A','B','backup')]
        for pc in (self.a,self.b):
            for name in ('paths.py','개인자료.py','백업관리.py'):
                dest = pc/paths.code.name/name
                dest.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(paths.code/name,dest)
        self.settings = paths.SETTINGS.relative_to(paths.top)
        self.data = paths.train().relative_to(paths.top)
        self.state = paths.BACKUP_STATE.name
        self.memo = paths.PRIVATE_DIRS[1].relative_to(paths.top)/'memo.txt'
        def put(p,v='test'):
            f = self.a/p.relative_to(paths.top)
            f.parent.mkdir(exist_ok=True,parents=True)
            f.write_text(v,encoding='utf8')
        put(paths.SETTINGS,json.dumps({'모델':'one','서버':{'키':'a-key'}}))
        put(paths.MODELS/'목록.json',json.dumps({'지금':'one','모델':{'one':{'섞음':{'a':.5,'b':.5}}}}))
        for m in ['one','a','b','ref_v5','vae_user']:
            put(paths.MODELS/f'{m}.safetensors')
        for d in (paths.PHYS, paths.HW8,paths.train()):
            put(d/'metadata.jsonl','{"file_name":"line.png"}\n')
            put(d/'line.png')
        for p in [paths.GLYPHS/'glyphs.pkl',paths.GLYPHS/'glyphs2.pkl',paths.GLYPHS/'종이.jpeg',
                  paths.TESTS/'real/read.json',paths.TESTS/'real/feat.npz',paths.BASE/'reference.png',
                  paths.PHYS/'refs.json',paths.top/self.memo]:
            put(p)
        self.call(self.a,'백업')
        self.call(self.b,'복원')

    def call(self,pc,op,ok=True):
        r = subprocess.run([sys.executable,'-X','utf8',pc/paths.code.name/'개인자료.py',op,self.folder],
                           cwd=pc,capture_output=True,encoding='utf8')
        self.assertEqual(r.returncode==0,ok,r.stdout+r.stderr)
        self.assertNotIn('Traceback',r.stderr)
        self.assertFalse((self.folder/'.backup.lock').exists())
        return r.stdout+r.stderr

    def test_update(self):
        self.call(self.a,'백업')
        self.assertEqual(len(list(self.folder.glob('*.zip'))),1)
        (self.b/self.settings).write_text(json.dumps({'모델':'one','서버':{'키':'b-key'}}))
        (self.a/self.memo).write_text('new')
        (self.a/self.settings).write_text(json.dumps({'모델':'one','서버':{'키':'a-key','option':1}}))
        self.call(self.a,'백업')
        with zipfile.ZipFile(self.folder/'변경_00001.zip') as z:
            self.assertEqual(len(z.namelist()),2)
        self.call(self.b,'백업',False)
        self.call(self.b,'미리보기')
        self.assertEqual((self.b/self.memo).read_text(),'test')
        self.call(self.b,'복원')
        self.assertEqual((self.b/self.memo).read_text(),'new')
        self.assertEqual(json.loads((self.b/self.settings).read_text('utf8'))['서버'],{'키':'b-key','option':1})
        (self.b/self.memo).write_text('back')
        self.call(self.b,'백업')
        self.call(self.a,'복원')
        self.assertEqual((self.a/self.memo).read_text(),'back')

    def test_conflict_and_corruption(self):
        (self.a/self.memo).write_text('A')
        (self.b/self.memo).write_text('B')
        self.call(self.a,'백업')
        self.call(self.b,'복원',False)
        self.assertEqual((self.b/self.memo).read_text(),'B')
        (self.b/self.memo).write_text('test')
        (self.folder/'변경_00001.zip').write_bytes(b'bad')
        self.call(self.b,'복원',False)
        self.assertEqual((self.b/self.memo).read_text(),'test')

    def test_rollback(self):
        (self.a/self.memo).write_text('changed')
        self.call(self.a,'백업')
        original=(self.b/self.state).read_bytes()
        script = self.b/paths.code.name/'개인자료.py'
        script.write_text(script.read_text('utf8').replace('def check():','def check():\n    sys.exit("test failure")'),encoding='utf8')
        self.call(self.b,'복원',False)
        self.assertEqual((self.b/self.memo).read_text(),'test')
        self.assertEqual((self.b/self.state).read_bytes(),original)

    def test_training_append_and_rewrite(self):
        meta = self.a/self.data/'metadata.jsonl'
        first = meta.read_bytes()
        meta.write_bytes(b'{"file_name":"line.png","text":"rewrite"}\n')
        self.call(self.a,'백업',False)
        meta.write_bytes(first+b'{"file_name":"new.png"}\n')
        (meta.parent/'new.png').write_bytes(b'new')
        self.call(self.a,'백업')
        self.call(self.b,'복원')
        self.assertEqual((self.b/self.data/meta.name).read_bytes(),meta.read_bytes())
        self.assertEqual((self.b/self.data/'new.png').read_bytes(),b'new')

    def test_missing_and_tampered(self):
        (self.a/self.memo).unlink()
        self.call(self.a,'백업',False)
        catalog = self.folder/'백업정보.json'
        versions = json.loads(catalog.read_text('utf8'))
        versions[0]['changes'].pop(self.memo.as_posix())
        catalog.write_text(json.dumps(versions),encoding='utf8')
        self.call(self.b,'미리보기',False)


if __name__ == '__main__':
    unittest.main()
