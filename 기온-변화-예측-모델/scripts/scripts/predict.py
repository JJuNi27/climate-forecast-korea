# scripts/predict.py
from pathlib import Path
import argparse, joblib, pandas as pd

def forecast_daily(region: str, steps: int):
    model_path = Path("models") / f"arima_{region}.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"모델 없음: {model_path}")
    m = joblib.load(model_path)
    pred = m.forecast(steps=steps)
    out = pd.DataFrame({"date": pd.date_range(start=pred.index[-1]-pred.index.freq*(steps-1),
                                              periods=steps, freq=pred.index.freq),
                        "region": region, "tavg_pred": pred.values})
    return out

def forecast_monthly(region: str, steps: int):
    model_path = Path("models") / f"sarima12_monthly_{region}.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"모델 없음: {model_path}")
    m = joblib.load(model_path)
    pred = m.forecast(steps=steps)  # MS(월시작) 주기
    out = pd.DataFrame({"month": pred.index, "region": region, "tavg_pred": pred.values})
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True, help="예: 서울, 수원, 천안, 울진 ...")
    ap.add_argument("--horizon", type=int, default=30, help="예측 길이(일/개월)")
    ap.add_argument("--freq", choices=["D","M"], default="D", help="D=일단위, M=월단위")
    args = ap.parse_args()

    if args.freq == "D":
        df = forecast_daily(args.region, args.horizon)
        out = Path("reports") / f"forecast_daily_{args.region}.csv"
    else:
        df = forecast_monthly(args.region, args.horizon)
        out = Path("reports") / f"forecast_monthly_{args.region}.csv"

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[DONE] 저장: {out}")
