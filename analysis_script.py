import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from pathlib import Path


valcode = "USD"
excel_path = r"C:\Users\user\PycharmProjects\Lab1\Oschadbank_USD_2024_2025.xlsx"

# Папка для результатів
out_dir = Path(valcode)
out_dir.mkdir(exist_ok=True)


def ts_stats(x: pd.Series) -> dict:
    return {
        "count": int(x.shape[0]),
        "mean": float(np.mean(x)),
        "std": float(np.std(x, ddof=1)),
        "var": float(np.var(x, ddof=1)),
        "min": float(np.min(x)),
        "q25": float(np.quantile(x, 0.25)),
        "median": float(np.median(x)),
        "q75": float(np.quantile(x, 0.75)),
        "max": float(np.max(x)),
        "skew": float(stats.skew(x, bias=False)),
        "kurtosis": float(stats.kurtosis(x, fisher=True, bias=False)),
    }

def save_stats_csv(stats_dict: dict, path: Path):
    pd.DataFrame([stats_dict]).to_csv(path, index=False)

def print_stats(title, stats_dict):
    print(f"\n=== {title} ===")
    for k, v in stats_dict.items():
        print(f"{k:25s} {v:.6f}")



df = pd.read_excel(excel_path)

df.columns = df.columns.str.strip().str.lower()
df["date"] = pd.to_datetime(df["date"])

df["rate"] = (
    df["rate"]
    .astype(str)
    .str.replace(",", ".", regex=False)
    .astype(float)
)

df = df.sort_values("date").reset_index(drop=True)


y = df["rate"].values
t = np.arange(len(y)).reshape(-1, 1)


lin = LinearRegression().fit(t, y)
y_lin = lin.predict(t)
r2_lin = r2_score(y, y_lin)


poly = PolynomialFeatures(degree=2, include_bias=True)
T2 = poly.fit_transform(t)
quad = LinearRegression().fit(T2, y)
y_quad = quad.predict(T2)
r2_quad = r2_score(y, y_quad)


trend_kind = "quadratic" if r2_quad >= r2_lin else "linear"
y_trend = y_quad if trend_kind == "quadratic" else y_lin


df_trend = df.copy()
df_trend["trend_kind"] = trend_kind
df_trend["y_trend"] = y_trend
df_trend["residual"] = df_trend["rate"] - df_trend["y_trend"]
df_trend.to_csv(out_dir / f"{valcode}_with_trend.csv", index=False)


rate_stats = ts_stats(df_trend["rate"])
rets = df_trend["rate"].pct_change().dropna()
rets_stats = ts_stats(rets)
resid_stats = ts_stats(df_trend["residual"])

save_stats_csv(rate_stats, out_dir / f"stats_rate_{valcode}.csv")
save_stats_csv(rets_stats, out_dir / f"stats_returns_{valcode}.csv")
save_stats_csv(resid_stats, out_dir / f"stats_residuals_{valcode}.csv")


print_stats("Статистика рівня ряду", rate_stats)
print_stats("Статистика приростів (returns)", rets_stats)
print_stats("Статистика залишків", resid_stats)


noise = np.random.normal(
    loc=resid_stats["mean"],
    scale=resid_stats["std"],
    size=len(y_trend)
)


synthetic_y = y_trend + noise


df_synth = pd.DataFrame({
    "date": df["date"],
    "real_rate": df["rate"],
    "synthetic_rate": synthetic_y
})
df_synth.to_excel(out_dir / f"synthetic_model_{valcode}.xlsx", index=False)


plt.figure(figsize=(12, 6))
plt.plot(df["date"], df["rate"], label="Real data", color="blue")
plt.plot(df["date"], synthetic_y, label="Synthetic data", color="orange", alpha=0.5)
plt.title(f"Порівняння реального проти синтетичного {valcode}/UAH")
plt.xlabel("Дата")
plt.ylabel("Ціна")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(out_dir / f"plot_synthetic_vs_real_{valcode}.png")
plt.close()


plt.figure(figsize=(10, 5))
plt.boxplot([df_trend["rate"], synthetic_y], tick_labels=["Реальні", "Синтетичні"], vert=False)
plt.title("Порівняння розподілів Boxplot: Реальні та синтетичні дані")
plt.xlabel("Курс")
plt.grid(True)
plt.tight_layout()
plt.savefig(out_dir / f"boxplot_real_vs_synthetic_{valcode}.png")
plt.close()


plt.figure(figsize=(10, 5))
plt.plot(df["date"], df["rate"], label="Справжні дані", color="blue")
plt.plot(df["date"], y_trend, label=f"{trend_kind.capitalize()} trend", color="red")
plt.title(f"{valcode}/UAH Реальна ціна + тренд")
plt.xlabel("Дата")
plt.ylabel("Курс")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(out_dir / f"plot_rate_trend_{valcode}.png")
plt.close()


plt.figure(figsize=(10, 4))
plt.plot(df["date"], df_trend["residual"], label="Residuals", color="purple")
plt.axhline(0, color="black", linestyle="--")
plt.title(f"Залишки (residuals) {valcode}/UAH")
plt.xlabel("Дата")
plt.ylabel("Залишки")
plt.grid(True)
plt.tight_layout()
plt.savefig(out_dir / f"plot_residuals_{valcode}.png")
plt.close()


plt.figure(figsize=(8, 5))
sns.histplot(df_trend["residual"], bins=30, kde=True, color="purple")
plt.title("Розподіл залишків")
plt.xlabel("Залишки")
plt.ylabel("Частота")
plt.tight_layout()
plt.savefig(out_dir / f"plot_residuals_hist_{valcode}.png")
plt.close()


fig, ax = plt.subplots(2, 1, figsize=(10, 8))
plot_acf(df_trend["residual"], ax=ax[0], lags=40)
plot_pacf(df_trend["residual"], ax=ax[1], lags=40)
ax[0].set_title("ACF залишків")
ax[1].set_title("PACF залишків")
plt.tight_layout()
plt.savefig(out_dir / f"plot_residuals_acf_pacf_{valcode}.png")
plt.close()


print("\nГотово! Усі результати знаходяться у папці:", out_dir)
