"""eval_v3 pre-checks: everything that must hold before a long v3 evaluation starts.

No heavy imports (no torch / POT / xgboost) so the checks run before the device is configured. Every problem is
reported with file, column, cause and fix; nothing is repaired (no row deletion, duplication or value replacement)."""
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/exp022_dp_benchmark'
DATASETS = ('adult', 'default_credit')

# Registered EXP-022 split (sha = EXP-103 freeze_record.json inputs_sha256; train_discrete and the EXP-067 TabDiff
# conversion are other registered training inputs of the same split, recorded with how they are linked to train.csv)
REGISTRY = {
    'adult': {
        'split_id': 'EXP-022 exp022_dp_benchmark/adult (StratifiedGroupKFold, prepare_exp022_data.py)',
        'files': {'train.csv': '2af45763d6fea7db763ff11f9bdd02148122fa0e85aafa14d4e1f361e7ef89e1',
                  'holdout.csv': '0e547edd14730b5c93f4234dbed2c73238a7854727d9654051aca9efc1e6626a',
                  'test.csv': '01d57448a9f59b5b4886b682731e76e6c115407ca780259033bde4c1430cf4b2',
                  'schema.json': 'a73d6e74ab68a13b14c9ca81f739e55ce96ee7dc6e2cbbec1932cca60862885e'},
        'train_inputs': {
            '2af45763d6fea7db763ff11f9bdd02148122fa0e85aafa14d4e1f361e7ef89e1': ('train.csv', '등록 Train 원본'),
            'cc5e219e6eb57bb525b5995d3606360027c8a5d174924d3f4b542d7b703bd66f': (
                'train_discrete.csv', '같은 EXP-022 준비 폴더의 구간화 Train (train.csv와의 sha 연결 기록은 없음)'),
            '506b6a6207cfd27781afdbbc1f176a3a734ec9cc4171915d12f2b8d6cf53936f': (
                'EXP-067 TabDiff X_num_train.npy', 'tabdiff_data/adult/provenance.json이 train.csv sha를 원본으로 기록'),
            'b68c0227fe2f293487f2f931cc73ec60c348a817656af635d2ae93adcd6e7781': (
                'EXP-067 TabDiff X_cat_train.npy', 'tabdiff_data/adult/provenance.json이 train.csv sha를 원본으로 기록'),
            'c7bb3051e225d3586879702d113c4598b184ada551c19bd91dd3a6de8c3c0abd': (
                'EXP-067 TabDiff y_train.npy', 'tabdiff_data/adult/provenance.json이 train.csv sha를 원본으로 기록')},
    },
    'default_credit': {
        'split_id': 'EXP-022 exp022_dp_benchmark/default_credit (StratifiedGroupKFold, prepare_exp022_data.py)',
        'files': {'train.csv': '390c1d6a7d0a2d45b9d0a172b487509cef2265e71d009cb52be369da386c30a6',
                  'holdout.csv': 'a5d880c29f90a50ef6f41602d603289e0f0f82a454bea74563aa8f2919601a46',
                  'test.csv': '0260ceb499b4ceb445f0bda20fe34a53337590d1fe827cf24fa6493f07705fc4',
                  'schema.json': '5ba9e8dd7c6ff3b74e59b9d561e2885c763c893a8b482ecd0b4e467d71336f07'},
        'train_inputs': {
            '390c1d6a7d0a2d45b9d0a172b487509cef2265e71d009cb52be369da386c30a6': ('train.csv', '등록 Train 원본'),
            'd295083e6e781f7faa4fab9ce7e00bf9bf0a5ebb277431cc070e7743d8573bc8': (
                'train_discrete.csv', '같은 EXP-022 준비 폴더의 구간화 Train (train.csv와의 sha 연결 기록은 없음)'),
            '2e6269d9710557486e80091642e8b031e2424c25352d4e29f1754c327d0cc642': (
                'EXP-067 TabDiff X_num_train.npy', 'tabdiff_data/default_credit/provenance.json이 train.csv sha를 원본으로 기록'),
            '19a15f0d9f9da14fc4e671ba97c855c249ba64d0493f6de6b6d1d129e106c3e3': (
                'EXP-067 TabDiff X_cat_train.npy', 'tabdiff_data/default_credit/provenance.json이 train.csv sha를 원본으로 기록'),
            'e2f311904f44efeca7f84b987519f73e33a769d8e8dcf579469d10d9ade8dbf8': (
                'EXP-067 TabDiff y_train.npy', 'tabdiff_data/default_credit/provenance.json이 train.csv sha를 원본으로 기록')},
    },
}
# Frozen evaluation code (sha = results/exp104_v3_paper_aligned/freeze/freeze_record.json); never edited by eval_v3
FROZEN_CODE = {
    '진원규/EXP-103_v3_reevaluation/scripts/exp103_common.py': '868588d41bbf704b74bcb9cac4d8a0234e6b3a59187e409859fe3c33668a849a',
    '진원규/EXP-103_v3_reevaluation/scripts/exp103_official_wsd.py': 'b0fe0e3539718359dda6efcfdd7c47122bad5c7610d9e3e634bde0f4f3afb585',
    '진원규/EXP-103_v3_reevaluation/scripts/exp103_rf_common_n.py': '069ff03bd8609b4860f2d2e8fa9ca970662950c923bfc777e43bf59ff209371f',
    'scripts/exp104_v3_paper_aligned.py': '379e49f29b3b37a83d237a5d9e51c0d541818912cde31bbda9ea43867ab79a82',
    'scripts/exp099_common.py': '002aca36907dbad79fa264530aa93f4d38a803be560559a44569652ff9a932d4',
    'scripts/exp074_common.py': 'e8aee21b46fd119a150659e15720300d38ab3271d30596e2aa6999e7ec678eef',
    'scripts/evaluate_exp027_job.py': '1bda14ccb0ebd005cc7820f8696e81e1398d39065586c225ddcd1da66d5ef0ee',
    'scripts/evaluate_exp026_run.py': 'dd473531ebe1be4a9e6fe3815b85ec521a86fc7eff6aa3446a34a28e17afb360',
    'scripts/evaluate_exp026_batch.py': '66bbdc565a42e1166bfecc8800c156699cb385be77560ebf060cbf483b89cec7',
    'scripts/exp085_common.py': '91daf594812d300bf4ff362bdfc1b11073543f7648614cc89cd6a9165ceef43e',
    'scripts/exp085_diagnose.py': '7eedb433b0621e0d5d9dbe4039215e0a1549776504ffa2be697f4d8a5f694d49',
    'scripts/exp095_common.py': 'b40bda5b70b14fc8d7ed7f92e151654a860931377fac8a754c5388e3de52d413',
    'third_party/DPSDA/pe/callback/tabular/compute_wsd.py': '19e39e6804b2cf0eed974ed6ac653f5c28168a1513027dab77df133940492eb5',
}
PROTOCOL_FILE = ROOT / '진원규/EXP-103_v3_reevaluation/results/freeze/protocol_v3.0.json'
PROTOCOL_SHA = 'f161814a699775780cf9dbd02d8ce90a72948e5a6351687b095bf96e7e237e51'
PROTOCOL_CHANGES = ROOT / '진원규/EXP-103_v3_reevaluation/results/freeze/protocol_changes.json'
ENVIRONMENT = {'numpy': '1.26.2', 'pandas': '2.1.4', 'scikit-learn': '1.2.2', 'xgboost': '2.0.3', 'POT': '0.9.1',
               'scipy': '1.11.4'}
ENV_PYTHON = ROOT / '.runtime/envs/privpgd/bin/python'
# Output folders that eval_v3 must never write into (frozen experiments and comparison tables)
PROTECTED = ['진원규', '결과표', '결과표(new)', 'data', 'results/exp103_local_only_real_copies',
             'results/exp104_v3_paper_aligned', 'results/baseline_pipeline_v1']
VALUE_FORMATS = ('decoded',)
MAX_EXAMPLES = 5


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


@dataclass
class Report:
    """Collected pre-check findings. errors stop the run; warnings and notes are stored with the result."""
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    def error(self, where, column, cause, fix):
        self.errors.append(dict(file=str(where), column=column, cause=cause, fix=fix))

    def warn(self, where, column, cause):
        self.warnings.append(dict(file=str(where), column=column, cause=cause))

    def note(self, where, column, cause):
        self.notes.append(dict(file=str(where), column=column, cause=cause))

    def text(self):
        lines = []
        for e in self.errors:
            lines.append(f"[오류] 파일: {e['file']}" + (f" | 열: {e['column']}" if e['column'] else '') +
                         f"\n       원인: {e['cause']}\n       수정: {e['fix']}")
        for w in self.warnings:
            lines.append(f"[경고] 파일: {w['file']}" + (f" | 열: {w['column']}" if w['column'] else '') +
                         f"\n       {w['cause']}")
        return '\n'.join(lines)


# ----------------------------------------------------------------------------------------------- environment

def check_environment(rep):
    import importlib.metadata as md
    import sys
    for name, want in ENVIRONMENT.items():
        try:
            have = md.version(name)
        except md.PackageNotFoundError:
            have = None
        if have != want:
            rep.error(sys.executable, None, f'패키지 {name} 버전 {have} ≠ 동결 평가 환경 {want}',
                      f'동결 환경의 Python으로 실행하세요: {ENV_PYTHON} scripts/eval_v3.py ...')
    for rel, want in FROZEN_CODE.items():
        p = ROOT / rel
        if not p.exists():
            rep.error(p, None, '동결 평가 코드 파일이 없습니다(폴더 이동·삭제)', '저장소의 원래 위치로 복원하세요. 이 파일은 수정하지 않습니다.')
        elif sha(p) != want:
            rep.error(p, None, '동결 평가 코드의 sha가 동결 기록과 다릅니다(코드가 바뀜)',
                      '코드를 동결 시점으로 되돌리세요. 지표를 바꾸려면 새 프로토콜 버전으로 기록해야 합니다.')
    if not PROTOCOL_FILE.exists() or sha(PROTOCOL_FILE) != PROTOCOL_SHA:
        rep.error(PROTOCOL_FILE, None, 'v3.0 프로토콜 파일이 없거나 sha가 다릅니다', 'EXP-103 동결 파일을 복원하세요.')


def check_split(dataset, rep, data_dir=None):
    """Registered EXP-022 Train / Holdout / Test / schema sha."""
    folder = Path(data_dir) if data_dir else DATA / dataset
    for name, want in REGISTRY[dataset]['files'].items():
        p = folder / name
        if not p.exists():
            rep.error(p, None, '등록된 평가 분할 파일이 없습니다', 'data/processed/exp022_dp_benchmark를 원래 상태로 복원하세요.')
        elif sha(p) != want:
            rep.error(p, None, f'등록된 분할과 sha가 다릅니다(등록 {want[:12]}…)',
                      '원본 분할을 수정하지 마세요. 다른 분할로는 이 파이프라인을 쓸 수 없습니다(지원 범위 밖).')


# ----------------------------------------------------------------------------------------------- synthetic CSV

def load_schema(dataset):
    return json.loads((DATA / dataset / 'schema.json').read_text())


def check_csv(path, dataset, rep):
    """Header, types, missing / infinite values, schema categories and ranges, target classes. Returns row count
    (or None when the file cannot be read). Allowed categories come from the registered schema, not from Train."""
    import csv
    import io
    path = Path(path)
    if not path.is_file():
        rep.error(path, None, '합성 CSV 파일이 없습니다', '--synthetic 또는 manifest의 path를 확인하세요.')
        return None
    schema = load_schema(dataset)
    fields, cols, target = schema['fields'], schema['columns'], schema['target']
    try:
        with open(path, newline='', encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader, None)
            rows = list(reader)
    except (UnicodeDecodeError, csv.Error) as e:
        rep.error(path, None, f'CSV로 읽을 수 없습니다: {e}', 'UTF-8, 쉼표 구분, 첫 줄 헤더 형식으로 저장하세요.')
        return None
    if not header:
        rep.error(path, None, '빈 파일이거나 헤더가 없습니다', '첫 줄에 열 이름을 넣으세요.')
        return None
    dup = sorted({c for c in header if header.count(c) > 1})
    for c in dup:
        rep.error(path, c, '같은 이름의 열이 두 번 이상 있습니다', '중복 열을 하나만 남기세요.')
    missing = [c for c in cols if c not in header]
    for c in missing:
        rep.error(path, c, '필수 열이 없습니다' + (' (타깃 열)' if c == target else ''),
                  f'{dataset} schema의 열 {len(cols)}개를 모두 같은 이름으로 넣으세요(docs/평가_파이프라인_v3.md 3절).')
    extra = [c for c in header if c not in cols]
    for c in extra:
        rep.error(path, c, '등록 schema에 없는 열입니다',
                  '이 열을 빼고 저장하세요(평가기는 열을 임의로 버리지 않습니다). 행 번호·id 열도 넣지 않습니다.')
    if dup or missing:
        return len(rows)
    idx = {c: header.index(c) for c in cols}
    bad_width = [i + 2 for i, r in enumerate(rows) if len(r) != len(header)]
    if bad_width:
        rep.error(path, None, f'열 개수가 헤더와 다른 행이 {len(bad_width)}개 있습니다(예: {bad_width[:MAX_EXAMPLES]}번째 줄)',
                  '값에 쉼표가 있으면 따옴표로 감싸고, 모든 행의 열 수를 맞추세요.')
        return len(rows)
    if not rows:
        rep.error(path, None, '데이터 행이 0개입니다', '합성 데이터 행을 넣으세요.')
        return 0
    for c in cols:
        f = fields[c]
        vals = [r[idx[c]] for r in rows]
        if f['type'] == 'cat':
            allowed = set(f['categories'])
            bad = {}
            for i, v in enumerate(vals):
                if v not in allowed:
                    bad.setdefault(v, i + 2)
            if bad:
                ex = ', '.join(f"'{v}'(줄 {ln})" for v, ln in list(bad.items())[:MAX_EXAMPLES])
                empty = '' in bad
                rep.error(path, c, f'schema에 없는 범주 값 {len(bad)}종: {ex}',
                          ("빈 칸은 허용하지 않습니다. 결측은 schema의 결측 표기"
                           f" '{schema.get('missing_value')}'로 쓰세요. " if empty else '') +
                          f"허용 값은 schema.json fields.{c}.categories(복원된 원래 범주 문자열)입니다. "
                          '구간 번호·정수 코드를 넣었다면 원래 범주로 복원하세요.')
        else:
            nonnum, nonfinite, low, high, frac = [], [], [], [], 0
            for i, v in enumerate(vals):
                try:
                    x = float(v)
                except ValueError:
                    nonnum.append((v, i + 2))
                    continue
                if not math.isfinite(x):
                    nonfinite.append((v, i + 2))
                elif x < f['min']:
                    low.append((v, i + 2))
                elif x > f['max']:
                    high.append((v, i + 2))
                elif x != int(x):
                    frac += 1
            fmt = lambda lst: ', '.join(f"'{v}'(줄 {ln})" for v, ln in lst[:MAX_EXAMPLES])
            if nonnum:
                rep.error(path, c, f'수치가 아니거나 빈 값 {len(nonnum)}개: {fmt(nonnum)}',
                          '수치 열에는 결측을 허용하지 않습니다. 모든 행에 유한한 실수를 넣으세요.')
            if nonfinite:
                rep.error(path, c, f'NaN·무한값 {len(nonfinite)}개: {fmt(nonfinite)}', '유한한 실수로 생성·복원하세요.')
            if low or high:
                rep.error(path, c, f"schema 범위 [{f['min']}, {f['max']}] 밖 값 {len(low) + len(high)}개: {fmt(low + high)}",
                          '등록된 공개 범위 안으로 생성·복원하세요(평가기는 잘라내지 않습니다).')
            if frac:
                rep.note(path, c, f'schema 형식은 int이지만 정수가 아닌 값 {frac}개(허용, 기록만)')
    tcats = fields[target]['categories']
    present = {r[idx[target]] for r in rows}
    if not all(t in present for t in tcats[:2]):
        rep.error(path, target, f'타깃 클래스가 하나뿐입니다(있는 값: {sorted(present)})',
                  'XGB·RF·C2ST 평가에는 두 클래스가 모두 필요합니다. 두 클래스를 모두 생성하세요.')
    looks_binned = all(fields[c]['type'] == 'cat' or all(v.isdigit() and int(v) < 64 for v in
                                                          (r[idx[c]] for r in rows[:2000]))
                       for c in cols)
    if looks_binned:
        rep.warn(path, None, '모든 수치 열이 0–63의 정수뿐이라 구간 번호처럼 보입니다. 이 검사는 판정 근거가 아닙니다. '
                             '입력이 복원된 실제 값인지 다시 확인하세요.')
    return len(rows)


# ----------------------------------------------------------------------------------------------- training split

def train_status(dataset, synthetic_path, metadata_path, confirmed, rep):
    """Training-split evidence for one output.
    recorded_match: generation metadata records a registered training input of this split.
    user_confirmed: no usable metadata; the user confirmed the output was generated from this Train.
    mismatch: metadata records another sha (never overridable). unverified: neither (run stops)."""
    reg = REGISTRY[dataset]['train_inputs']
    syn_sha = sha(synthetic_path) if Path(synthetic_path).is_file() else None
    meta, source = None, None
    if metadata_path:
        p = Path(metadata_path)
        if not p.is_file():
            rep.error(p, None, '지정한 생성 메타데이터 파일이 없습니다', '경로를 고치거나 지정을 빼세요.')
            return dict(status='error')
        meta, source = json.loads(p.read_text()), str(p)
        if 'train_sha256' not in meta:
            rep.error(p, None, '생성 메타데이터에 train_sha256이 없습니다',
                      '생성에 쓴 Train 파일의 sha256을 train_sha256으로 기록하거나, 메타데이터 지정을 빼고 --confirm-train-split을 쓰세요.')
            return dict(status='error')
        if meta.get('synthetic_sha256') not in (None, syn_sha):
            rep.error(p, None, '생성 메타데이터의 synthetic_sha256이 이 CSV와 다릅니다(다른 출력의 메타데이터)',
                      '이 CSV를 만든 실행의 메타데이터를 지정하세요.')
            return dict(status='error')
    else:
        auto = Path(synthetic_path).with_name('run_metadata.json')
        if auto.is_file():
            try:
                m = json.loads(auto.read_text())
            except ValueError:
                m = {}
            if 'train_sha256' in m and m.get('synthetic_sha256') == syn_sha:
                meta, source = m, str(auto) + ' (자동 감지: synthetic_sha256 일치)'
    if meta is not None:
        got = meta['train_sha256']
        if got in reg:
            kind, link = reg[got]
            return dict(status='recorded_match', train_input=kind, link=link, metadata=source, train_sha256=got,
                        meaning='생성 메타데이터의 기록이 등록 학습 입력과 일치(기록 일치). 실제로 그 파일을 읽었다는 증명은 아님')
        rep.error(source, 'train_sha256', f'기록된 Train sha {got[:12]}…가 {dataset} 등록 학습 입력과 다릅니다',
                  '다른 Train으로 생성한 출력은 이 분할로 평가할 수 없습니다. 확인 플래그로도 덮어쓸 수 없습니다.')
        return dict(status='mismatch', metadata=source, train_sha256=got)
    if confirmed:
        return dict(status='user_confirmed', meaning='생성 메타데이터 없음. 사용자가 이 Train으로 생성했다고 확인(사용자 확인)')
    rep.error(synthetic_path, None, '학습 분할 미검증: 생성 메타데이터(train_sha256)가 없습니다. MIA는 출력이 이 Train으로 '
              '생성됐다는 전제가 있어야 의미가 있어 평가를 시작하지 않습니다',
              '생성 메타데이터를 --generation-metadata(또는 manifest의 generation_metadata)로 지정하거나, '
              f'{dataset} 등록 Train으로 생성한 것이 맞으면 --confirm-train-split(또는 train_split_confirmed: true)을 쓰세요.')
    return dict(status='unverified')


# ----------------------------------------------------------------------------------------------- output folder

def check_out(out, rep):
    out = Path(out).resolve()
    for p in PROTECTED:
        q = (ROOT / p).resolve()
        if out == q or q in out.parents:
            rep.error(out, None, f'보호 경로({p}) 아래에는 결과를 쓰지 않습니다', 'results/<내 실험 이름>/... 같은 새 경로를 지정하세요.')
    if out.exists() and any(out.iterdir()):
        rep.error(out, None, '출력 폴더가 이미 있고 비어 있지 않습니다(기존 결과 덮어쓰기 방지)', '새 폴더 이름을 지정하세요.')
