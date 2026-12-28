"""python sync_models.py <目标仓库>：让目标仓库和 models.json 完全一致。逐个下载、上传、删本地，磁盘放得下。"""
import json, os, shutil, sys
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download

target = sys.argv[1]
want = {m["path"]: m for m in json.load(open(os.path.join(os.path.dirname(__file__), "..", "models.json")))}
api = HfApi()
api.create_repo(target, private=False, exist_ok=True)
have = {f.path: f.size for f in api.list_repo_tree(target, recursive=True) if hasattr(f, "size")}
todo = [m for p, m in want.items() if have.get(p) != m["size"]]
small = [m for m in todo if m["size"] < 50e6]
for group in [small] * bool(small) + [[m] for m in todo if m["size"] >= 50e6]:
    ops = []
    for m in group:
        f = hf_hub_download(m["repo"], m["file"], revision=m["revision"], local_dir="_dl/" + m["repo"].replace("/", "_"))
        assert os.path.getsize(f) == m["size"], f"{m['path']}: size differs from models.json"
        ops.append(CommitOperationAdd(m["path"], f))
    api.create_commit(target, ops, commit_message="Add " + (group[0]["path"] if len(group) == 1 else f"{len(group)} small files"))
    print("added", *(m["path"] for m in group), flush=True)
    shutil.rmtree("_dl")
extra = [p for p in have if p not in want and p not in (".gitattributes", "README.md")]
if extra:
    api.create_commit(target, [CommitOperationDelete(p) for p in extra], commit_message=f"Remove {len(extra)} files")
have = {f.path: f.size for f in api.list_repo_tree(target, recursive=True) if hasattr(f, "size")}
bad = [p for p, m in want.items() if have.get(p) != m["size"]]
assert not bad, bad
print(f"{len(want)} files, {sum(m['size'] for m in want.values()) / 1e9:.1f} GB")
print("MODEL_SHA", api.model_info(target).sha)
