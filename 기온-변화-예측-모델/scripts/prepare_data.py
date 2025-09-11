# 역할: data/raw 폴더의 ASOS CSV들을 읽어
#       [region,date,tavg,tmax,tmin] 형식으로 표준화 → data/processed/train.csv 저장
from pathlib import Path
import pandas as pd
import re

RAW = Path("data/raw")
PROC = Path("data/processed")
PROC.mkdir(parents=True, exist_ok=True)

# KMA CSV는 보통 cp949 인코딩, 가끔 utf-8-sig도 있으니 두 번 시도
def read_kma_csv(fp: Path) -> pd.DataFrame:
    for enc in ("cp949", "utf-8-sig"):
        try:
            return pd.read_csv(
                fp, encoding=enc, on_bad_lines="skip", low_memory=False
            )
        except Exception:
            continue
    # 마지막 시도: 인코딩 자동 추정 실패 시 에러 올림
    return pd.read_csv(fp, on_bad_lines="skip", low_memory=False)

def find_col(cols, keyword):
    # '평균기온(°C)' / '평균기온(℃)' 등 표현 다양성 대응
    for c in cols:
        if keyword in c:
            return c
    return None

def extract_region_from_filename(name: str) -> str:
    # 예: "서울 기상청(2010~2019).csv" -> "서울"
    m = re.match(r"^([^\s(]+)\s", name)
    return m.group(1) if m else name.split(".")[0]

def main():
    all_rows = []
    files = sorted(RAW.glob("*.csv"))
    if not files:
        print("[INFO] data/raw 폴더에 CSV가 없습니다."); return

    for fp in files:
        df = read_kma_csv(fp)
        cols = list(df.columns)

        # 필수 컬럼 찾기
        date_col = find_col(cols, "일시")
        site_col = find_col(cols, "지점명")
        tavg_col = find_col(cols, "평균기온")
        tmax_col = find_col(cols, "최고기온")
        tmin_col = find_col(cols, "최저기온")

        if date_col is None or (tavg_col is None and (tmax_col is None or tmin_col is None)):
            print(f"[WARN] {fp.name} : 필요한 컬럼을 찾지 못했습니다. (건너뜀)")
            continue

        # 지역명: 지점명이 있으면 사용, 없으면 파일명에서 추출
        if site_col and site_col in df.columns:
            region_series = df[site_col].astype(str).str.strip()
            # 파일명이 더 구체적이면 파일명 기준으로 덮어쓰기
            region_file = extract_region_from_filename(fp.name)
            # 예: '서울', '수원', '천안', '울진', '부산', '인천' 로 통일
            region = region_file
        else:
            region = extract_region_from_filename(fp.name)

        use_cols = { "date": date_col }
        if tavg_col: use_cols["tavg"] = tavg_col
        if tmax_col: use_cols["tmax"] = tmax_col
        if tmin_col: use_cols["tmin"] = tmin_col

        sub = df[list(use_cols.values())].copy()
        sub.columns = list(use_cols.keys())

        # 형 변환
        sub["date"] = pd.to_datetime(sub["date"], errors="coerce")
        for c in ("tavg","tmax","tmin"):
            if c in sub.columns:
                sub[c] = pd.to_numeric(sub[c], errors="coerce")

        # 기간 필터 (2010-01-01 ~ 2023-12-31)
        sub = sub[(sub["date"] >= "2010-01-01") & (sub["date"] <= "2023-12-31")]

        # 지역 컬럼 추가
        sub.insert(0, "region", region)

        # 평균기온이 없으면 (tmax,tmin 둘 다 있으면) 평균으로 보정
        if "tavg" not in sub.columns and {"tmax","tmin"}.issubset(sub.columns):
            sub["tavg"] = (sub["tmax"] + sub["tmin"]) / 2.0

        # 최소 컬럼만 남김
        sub = sub[["region","date","tavg","tmax","tmin"]]
        all_rows.append(sub)

        print(f"[OK] 로드: {fp.name} → {len(sub):,}행")

    if not all_rows:
        print("[INFO] 처리된 데이터가 없습니다."); return

    out = pd.concat(all_rows, ignore_index=True).sort_values(["region","date"])
    out.to_csv(PROC / "train.csv", index=False, encoding="utf-8-sig")
    print(f"[DONE] 저장: data/processed/train.csv ({len(out):,}행)")

if __name__ == "__main__":
    main()

 