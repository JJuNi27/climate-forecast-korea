# 역할: region별 일일 평균기온(tavg)으로 간단 ARIMA 그리드서치(비계절) + 검증
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

PROC = Path("data/processed")
MODELS = Path("models"); MODELS.mkdir(parents=True, exist_ok=True)
FIGS = Path("reports/figures"); FIGS.mkdir(parents=True, exist_ok=True)
REPORTS = Path("reports"); REPORTS.mkdir(parents=True, exist_ok=True)

def eval_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae  = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1e-6, y_true))) * 100
    return mae, rmse, mape

def fit_best_arima(y):
    # 소형 그리드: p,d,q ∈ {0,1,2} (과제용 속도/안정성 균형)
    best = {"aic": np.inf, "order": None, "model": None}
    for p in (0,1,2):
        for d in (0,1,2):
            for q in (0,1,2):
                if p==d==q==0:  # 완전(0,0,0)은 제외
                    continue
                try:
                    m = SARIMAX(y, order=(p,d,q), enforce_stationarity=False, enforce_invertibility=False)
                    res = m.fit(disp=False)
                    if res.aic < best["aic"]:
                        best = {"aic": res.aic, "order": (p,d,q), "model": res}
                except Exception:
                    continue
    return best["model"], best["order"], best["aic"]

def main():
    f = PROC / "train.csv"
    if not f.exists():
        print("[INFO] data/processed/train.csv 가 없습니다. 먼저 prepare_data.py 실행하세요."); return

    df = pd.read_csv(f, parse_dates=["date"])
    results = []

    for region, g in df.groupby("region"):
        g = g.sort_values("date")
        y = g.set_index("date")["tavg"].asfreq("D")    # 일 단위로 강제
        y = y.interpolate(limit_direction="both")      # 결측 보간

        n = len(y)
        val_len = max(90, min(365, int(n*0.2)))
        y_tr, y_va = y.iloc[:-val_len], y.iloc[-val_len:]

        model, order, aic = fit_best_arima(y_tr)
        preds = model.forecast(steps=len(y_va))
        mae, rmse, mape = eval_metrics(y_va.values, preds.values)

        # 전체 데이터로 재학습 후 저장 (보고서/예측용)
        final_model, _, _ = fit_best_arima(y)
        joblib.dump(final_model, MODELS / f"arima_{region}.pkl")

        # 그래프 저장
        plt.figure(figsize=(10,4))
        plt.plot(y_tr.index, y_tr.values, label="train")
        plt.plot(y_va.index, y_va.values, label="valid")
        plt.plot(y_va.index, preds.values, label=f"pred (order={order})")
        plt.title(f"{region} | MAE={mae:.2f}, RMSE={rmse:.2f}, MAPE={mape:.1f}% | AIC={aic:.1f}")
        plt.legend(); plt.tight_layout()
        plt.savefig(FIGS / f"{region}_forecast.png"); plt.close()

        results.append({
            "region": region, "n": n, "val_len": val_len,
            "order": str(order), "AIC": aic,
            "MAE": mae, "RMSE": rmse, "MAPE": mape
        })
        print(f"[OK] {region} | order={order} | MAE={mae:.2f}, RMSE={rmse:.2f}, MAPE={mape:.1f}%")

    pd.DataFrame(results).sort_values("region").to_csv(
        REPORTS / "arima_metrics.csv", index=False, encoding="utf-8-sig"
    )
    print("[DONE] 결과표 저장: reports/arima_metrics.csv")

if __name__ == "__main__":
    main()
