# 역할: region별 '월평균 기온'으로 SARIMA(12) 학습/검증/그래프/지표 저장
from pathlib import Path
import warnings, numpy as np, pandas as pd, joblib, matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

PROC = Path("data/processed")
MODELS = Path("models"); MODELS.mkdir(parents=True, exist_ok=True)
FIGS  = Path("reports/figures"); FIGS.mkdir(parents=True, exist_ok=True)
REPO  = Path("reports"); REPO.mkdir(parents=True, exist_ok=True)

def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, float); y_pred = np.asarray(y_pred, float)
    mae  = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred)**2))
    mape = np.mean(np.abs((y_true - y_pred)/np.where(y_true==0,1e-6,y_true)))*100
    return mae, rmse, mape

def fit_best(yM):
    """간단 그리드: (p,d,q)∈{0,1,2}, (P,D,Q, s=12)에서 P,Q,D∈{0,1}"""
    best = {"aic": np.inf, "order": None, "sorder": None, "model": None}
    for p in (0,1,2):
        for d in (0,1,2):
            for q in (0,1,2):
                if p==d==q==0:  # 완전(0,0,0) 제외
                    continue
                for P in (0,1):
                    for D in (0,1):
                        for Q in (0,1):
                            try:
                                m = SARIMAX(
                                    yM, order=(p,d,q),
                                    seasonal_order=(P,D,Q,12),
                                    trend="c",
                                    enforce_stationarity=False,
                                    enforce_invertibility=False,
                                )
                                r = m.fit(disp=False)
                                if r.aic < best["aic"]:
                                    best = {"aic": r.aic, "order": (p,d,q),
                                            "sorder": (P,D,Q,12), "model": r}
                            except Exception:
                                continue
    return best["model"], best["order"], best["sorder"], best["aic"]

def main():
    f = PROC / "train.csv"
    if not f.exists():
        print("[INFO] 먼저 scripts/prepare_data.py 실행하세요."); return
    df = pd.read_csv(f, parse_dates=["date"])

    out_rows = []
    for region, g in df.groupby("region"):
        g = g.sort_values("date")
        # 월 시작 기준으로 월평균
        yM = g.set_index("date")["tavg"].resample("MS").mean()
        # 결측 보완(앞뒤 보간)
        yM = yM.interpolate(limit_direction="both")

        n = len(yM)
        val_len = max(6, min(12, int(n*0.2)))  # 최근 6~12개월 검증
        y_tr, y_va = yM.iloc[:-val_len], yM.iloc[-val_len:]

        model, order, sorder, aic = fit_best(y_tr)
        preds = model.forecast(steps=len(y_va))
        mae, rmse, mape = metrics(y_va.values, preds.values)

        # 전체 월데이터로 재학습 저장
        final_model, _, _, _ = fit_best(yM)
        joblib.dump(final_model, MODELS / f"sarima12_monthly_{region}.pkl")

        # 그래프 저장
        plt.figure(figsize=(10,4))
        plt.plot(y_tr.index, y_tr.values, label="train")
        plt.plot(y_va.index, y_va.values, label="valid")
        plt.plot(y_va.index, preds.values, label=f"pred {order}x{sorder}")
        plt.title(f"{region} (Monthly) | MAE={mae:.2f}, RMSE={rmse:.2f}, MAPE={mape:.1f}% | AIC={aic:.1f}")
        plt.legend(); plt.tight_layout()
        plt.savefig(FIGS / f"{region}_forecast_monthly.png"); plt.close()

        out_rows.append({
            "region": region, "n_months": n, "val_months": val_len,
            "order": str(order), "seasonal_order": str(sorder),
            "AIC": aic, "MAE": mae, "RMSE": rmse, "MAPE": mape
        })
        print(f"[OK] {region}: order={order} x {sorder} | MAE={mae:.2f}, RMSE={rmse:.2f}, MAPE={mape:.1f}%")

    pd.DataFrame(out_rows).sort_values("region").to_csv(REPO / "arima_metrics_monthly.csv",
                                                       index=False, encoding="utf-8-sig")
    print("[DONE] 결과표 저장: reports/arima_metrics_monthly.csv")

if __name__ == "__main__":
    main()
