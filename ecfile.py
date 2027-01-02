"""유럽중기예보센터(ECMWF) 공개 자료에서 한국 칸만 뽑아 앱이 읽는 파일 하나(ec.json)를 만듦
쓰는 법: python ecfile.py <내보낼 ec.json> [YYYYMMDDHH]      필요한 것: pip install eccodes numpy
  · 시각을 안 주면 나와 있는 가장 새 00시나 12시(UTC) 자료. 이미 그 자료로 만든 파일이면 아무것도 안 함
  · 자료: https://data.ecmwf.int/forecasts (CC BY 4.0 와 ECMWF 이용 조건, 열쇠 없음). 0.25도 칸, 144시간까지 3시간마다, 360시간까지 6시간마다
  · 필요한 항목의 바이트 범위만 받음(한 번에 약 350MB, 다섯 개씩). 한국 밖 값은 바로 버림
  · 나가는 파일 모양은 src/weather.js ecDays 설명과 같음. 지난 이틀과 아직 하루를 다 덮지 못한 오늘은 앞 파일 값을 이어 씀
  · 중간에 실패하면 앞 파일을 그대로 둠(앱은 셈한 때에서 36시간 넘은 파일을 안 씀)"""
import concurrent.futures as cf, datetime as dt, http.client, json, math, os, re, sys, time, urllib.error, urllib.request
try:
    import numpy as np
except ImportError:   # --new 는 numpy 없이도 됨
    np = None

BASE = 'https://data.ecmwf.int/forecasts/{d}/{h}z/ifs/0p25/oper/{d}{h}0000-{s}h-oper-fc.'
STEPS = list(range(0, 145, 3)) + list(range(150, 361, 6))
# 순간풍속과 최고·최저기온은 구간마다 이름이 다름(93~144시간은 10fg3, 150시간부터 10fg · mx2t6)
# 90시간까지의 10fg 는 3시간이 아니라 마지막 1시간의 최대(메시지 머리로 확인) — 없는 시간은 지어내지 않음(앱이 '순간풍속은 더 셀 수 있음'을 보임)
SAME = {'10fg': 'fg', '10fg3': 'fg', '10fg6': 'fg', 'max_10fg3': 'fg', 'max_10fg6': 'fg', 'mx2t3': 'mx', 'mx2t6': 'mx', 'mn2t3': 'mn', 'mn2t6': 'mn', '2t': 't', '10u': 'u', '10v': 'v', 'tp': 'tp', 'sf': 'sf', 'tcc': 'cc'}
LA0, LO0, ST = 33.0, 124.5, 0.25
LAT, LON = (LA0 + np.arange(24) * ST, LO0 + np.arange(28) * ST) if np else (None, None)   # 북위 33~38.75, 동경 124.5~131.25


def get(url, rng=None):
    for k in range(5):
        try:
            q = urllib.request.Request(url, headers={'Range': rng} if rng else {})
            with urllib.request.urlopen(q, timeout=60) as r:
                b = r.read()
            if rng:
                a, z = map(int, rng[6:].split('-'))
                if len(b) != z - a + 1:
                    raise IOError('길이가 다름')
            return b
        except urllib.error.HTTPError as e:
            if e.code == 404 or k == 4:
                raise
            if e.code == 429:   # 붐비면 서버가 말한 만큼(없으면 2분) 기다림
                w = e.headers.get('Retry-After') or ''
                time.sleep(min(300, int(w)) if w.isdigit() else 120)
        except (OSError, http.client.HTTPException):   # 받다가 끊긴 것(IncompleteRead)도 다시
            if k == 4:
                raise
        time.sleep(3 * (k + 1))


def step(run, s, only=None):
    import eccodes as ec
    u, o = BASE.format(d=run[:8], h=run[8:], s=s), {}
    for line in get(u + 'index').decode().splitlines():
        x = json.loads(line)
        n = SAME.get(x['param'])
        if not n or x['levtype'] != 'sfc' or (only and x['param'] not in only):
            continue
        g = ec.codes_new_from_message(get(u + 'grib2', 'bytes=%d-%d' % (x['_offset'], x['_offset'] + x['_length'] - 1)))
        ni, nj = ec.codes_get(g, 'Ni'), ec.codes_get(g, 'Nj')
        la, lo = ec.codes_get(g, 'latitudeOfFirstGridPointInDegrees'), ec.codes_get(g, 'longitudeOfFirstGridPointInDegrees')
        v = ec.codes_get_values(g).reshape(nj, ni)
        ec.codes_release(g)
        o[n] = v[np.ix_(np.round((la - LAT) / ST).astype(int), np.round((LON - lo) / ST).astype(int) % ni)].astype('f4')
    return s, o


def chill(t, w):   # 기상청 겨울 체감온도(src/weather.js kmaChill 과 같은 식)
    if t > 10 or w < 1.3:
        return t
    v = (w * 3.6) ** 0.16
    return 13.12 + 0.6215 * t - 11.37 * v + 0.3965 * v * t


def days(run, F, i, j):
    """한 칸의 날마다 아홉 수. 하루를 거의 다 덮은 날(21시간)만"""
    t0 = dt.datetime.strptime(run, '%Y%m%d%H') + dt.timedelta(hours=9)
    D, S = {}, sorted(F)
    at = lambda s, k: float(F[s][k][i, j]) if k in F[s] else None
    new = lambda: dict(h=0.0, tp=0.0, sf=0.0, dtp=0.0, dsf=0.0, w=-1.0, wd=0.0, g=None, hi=-99.0, lo=99.0, feel=99.0, cc=[])
    for q, s in enumerate(S):
        e = t0 + dt.timedelta(hours=s)
        u, v, t = at(s, 'u'), at(s, 'v'), at(s, 't') - 273.15
        w = math.hypot(u, v)
        x = D.setdefault((e - dt.timedelta(hours=1)).date(), new())
        if w > x['w']:
            x['w'], x['wd'] = w, (math.degrees(math.atan2(-u, -v)) + 360) % 360
        # 6시간 구간이 자정을 걸치면(21시~3시) 구간 최고·최저는 어느 날 것인지 몰라 안 씀(21시·3시 그 시각 기온은 제 날에 들어감)
        b = (t0 + dt.timedelta(hours=S[q - 1])).date() if q else None
        own = q and b == (e - dt.timedelta(hours=1)).date()
        hi, lo = (at(s, 'mx'), at(s, 'mn')) if own else (None, None)
        x['hi'] = max(x['hi'], t, hi - 273.15 if hi is not None else -99)
        x['lo'] = min(x['lo'], t, lo - 273.15 if lo is not None else 99)
        x['feel'] = min(x['feel'], chill(t, w))
        if 9 <= e.hour <= 18:
            x['cc'].append(at(s, 'cc'))
        if not q:
            continue
        g = at(s, 'fg')
        if g is not None:   # 걸친 구간의 순간풍속은 두 날에 모두(안전한 쪽)
            for y in (x,) if own else (x, D.setdefault(b, new())):
                y['g'] = max(y['g'] or 0, g)
        # 쌓인 양의 차이를 시간대로 나눔(자정을 걸치면 양쪽에)
        p = S[q - 1]
        n = s - p
        tp, sf = max(0, at(s, 'tp') - at(p, 'tp')) * 1000, max(0, at(s, 'sf') - at(p, 'sf')) * 1000
        for h in range(n):
            m = t0 + dt.timedelta(hours=p + h)
            y = D.setdefault(m.date(), new())
            y['h'] += 1
            y['tp'] += tp / n
            y['sf'] += sf / n
            if 6 <= m.hour < 21:
                y['dtp'] += tp / n
                y['dsf'] += sf / n
    out = {}
    for d, x in D.items():
        if x['h'] < 21 or not x['cc']:
            continue
        r, cc = x['dsf'] / x['dtp'] if x['dtp'] else 0, sum(x['cc']) / len(x['cc'])
        k = (5 if r > 0.7 else 4 if r > 0.3 else 3) if x['dtp'] >= 0.5 else 0 if cc < 0.55 else 1 if cc < 0.85 else 2
        T = lambda v: int(round(v * 10))
        rain = x['tp'] - x['sf']   # 비 = 모두 - 눈 녹은 물. 반올림하기 전에 빼고 0.1mm 가 안 되는 찌꺼기는 0
        out[d.isoformat()] = [k, T(x['hi']), T(x['lo']), T(x['w']), None if x['g'] is None else T(max(x['g'], x['w'])), int(round(x['wd'] / 10)) % 36, T(rain) if rain >= 0.1 else 0, T(x['sf'] * 0.7), T(x['feel'])]
    return out


def cells():
    """쓸 칸(cells.json). 다시 만들기: python ecfile.py --cells <wrn_area.gs>. 읍·면·동이 하나라도 가까이 있는 칸만(바다 한가운데는 뺌)"""
    return [tuple(x) for x in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cells.json')))]


def make_cells(src):
    c = set()
    for p in re.findall(r"'[^'|]*\|[^'|]*\|[^'|]*\|([0-9a-z]+)'", open(src, encoding='utf8').read()):
        for a in range(0, len(p) - 5, 6):
            y, x = (int(p[a:a + 3], 36) / 1000 + 32 - LA0) / ST, (int(p[a + 3:a + 6], 36) / 1000 + 124 - LO0) / ST
            for r in (math.floor(y), math.floor(y) + 1):
                for q in (math.floor(x), math.floor(x) + 1):
                    if 0 <= r < len(LAT) and 0 <= q < len(LON):
                        c.add((r, q))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cells.json'), 'w') as f:
        json.dump(sorted(c), f, separators=(',', ':'))
    print(len(c), '칸')


def build(run, F, prev=None):
    t = dt.datetime.strptime(run, '%Y%m%d%H') + dt.timedelta(hours=9)
    d0, old = t.date() - dt.timedelta(days=2), {}
    if prev and prev.get('v') == 1 and prev.get('n'):
        p0 = dt.date.fromisoformat(prev['d0'])
        old = {k: {(p0 + dt.timedelta(days=n)).isoformat(): v[n * 9:n * 9 + 9] for n in range(prev['n'])} for k, v in prev['c'].items()}
    C, n = {}, 0
    for i, j in cells():
        k = '%d,%d' % (i, j)
        C[k] = {**{d: v for d, v in old.get(k, {}).items() if v[0] is not None and d <= t.date().isoformat()}, **days(run, F, i, j)}
        n = max(n, (dt.date.fromisoformat(max(C[k])) - d0).days + 1)
    none = [None] * 9
    return dict(v=1, run=run, d0=d0.isoformat(), n=n, la=LA0, lo=LO0, st=ST,
                c={k: sum((v.get((d0 + dt.timedelta(days=m)).isoformat(), none) for m in range(n)), []) for k, v in C.items()})


def newest():
    t = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    t = t.replace(hour=t.hour // 12 * 12, minute=0, second=0, microsecond=0)
    for k in range(5):
        run = (t - dt.timedelta(hours=12 * k)).strftime('%Y%m%d%H')
        try:
            get(BASE.format(d=run[:8], h=run[8:], s=360) + 'index')
            return run
        except urllib.error.HTTPError as e:
            if e.code != 404:   # 서버가 잠깐 안 되는 것을 '아직 없음'으로 보고 옛 판을 고르지 않음
                raise
    raise SystemExit('나와 있는 자료를 못 찾음')


def have(out):
    """앞 파일. 없거나 깨졌으면 None(없는 것으로 봄)"""
    try:
        j = json.load(open(out, encoding='utf8'))
        ok = j['v'] == 1 and re.fullmatch(r'\d{10}', j['run']) and dt.date.fromisoformat(j['d0']) and j['n'] > 0 and j['c'] and all(len(v) == j['n'] * 9 for v in j['c'].values())
        return j if ok else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def main():
    if sys.argv[1] == '--new':   # 새 예보가 있으면 그 시각만 적음(목록 하나만 읽음), 없으면 빈 줄
        run = newest()
        print('' if (have(sys.argv[2]) or {}).get('run', '') >= run else run)
        return
    if sys.argv[1] == '--cells':
        return make_cells(sys.argv[2])
    out = sys.argv[1]
    prev = have(out)
    run = sys.argv[2] if len(sys.argv) > 2 else newest()
    if prev and prev['run'] >= run:   # 지금 있는 판보다 옛 판이면 절대 안 씀
        print('이미 최신', prev['run'])
        return
    with cf.ThreadPoolExecutor(5) as ex:
        F = dict(ex.map(lambda s: step(run, s), STEPS))
    lack = [s for s in STEPS if not {'t', 'u', 'v', 'tp', 'sf', 'cc'} <= set(F[s]) or (s and not {'fg', 'mx', 'mn'} <= set(F[s]))]
    if lack:
        raise SystemExit('빠진 항목이 있음(시간 %s) — 앞 파일을 그대로 둠' % lack)
    j = build(run, F, prev)
    if j['n'] < 15 or len(j['c']) < 150:
        raise SystemExit('날이나 칸이 모자람 — 앞 파일을 그대로 둠')
    with open(out + '.tmp', 'w', encoding='utf8') as f:
        json.dump(j, f, separators=(',', ':'))
    os.replace(out + '.tmp', out)
    print('만듦', run, j['d0'], j['n'], '일', len(j['c']), '칸', os.path.getsize(out), 'B')


if __name__ == '__main__':
    main()
