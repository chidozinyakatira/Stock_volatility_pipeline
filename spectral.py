"""Power spectral density of each stock's GARCH conditional volatility."""
import pandas as pd
from scipy.signal import periodogram

DATA_DIR = "data"


def run_all_spectral():
    vol = pd.read_csv(f"{DATA_DIR}/volatility.csv", index_col=0, parse_dates=True)
    frames = []
    for ticker in vol.columns:
        # Sampling unit is one trading day; the mean is removed by default
        freq, power = periodogram(vol[ticker].dropna().to_numpy())
        freq, power = freq[1:], power[1:]  # drop zero frequency (no period)
        frames.append(pd.DataFrame({
            "ticker": ticker,
            "frequency": freq,
            "period_days": 1 / freq,
            "power": power,
        }))
    result = pd.concat(frames, ignore_index=True)
    result.to_csv(f"{DATA_DIR}/spectral.csv", index=False)
    print(f"  Spectral results saved: {result.shape}")
    return result


if __name__ == "__main__":
    run_all_spectral()
