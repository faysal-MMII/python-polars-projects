import polars as pl
import pandas as pd
import time

# --- Sample data (you can replace with real CSV later) ---
def create_sample_data():
    """Creates fake stock data - replace with real CSV in production"""
    dates = pl.date_range(
        start=pl.date(2023, 1, 1),
        end=pl.date(2024, 12, 31),
        interval="1d",
        eager=True
    )
    
    import random
    random.seed(42)
    
    data = {
        "date": dates,
        "symbol": ["AAPL"] * len(dates),
        "price": [150 + random.uniform(-10, 10) for _ in range(len(dates))],
        "volume": [random.randint(50_000_000, 150_000_000) for _ in range(len(dates))]
    }
    
    return pl.DataFrame(data)


# --- POLARS VERSION ---
def analyze_with_polars(df):
    """Fast analysis with Polars"""
    
    # 1. Total return
    first_price = df.select(pl.col("price").first()).item()
    last_price = df.select(pl.col("price").last()).item()
    total_return = ((last_price - first_price) / first_price) * 100
    
    # 2. Best and worst day
    daily_change = df.with_columns(
        ((pl.col("price") - pl.col("price").shift(1)) / pl.col("price").shift(1) * 100)
        .alias("daily_return")
    )
    best_day = daily_change.filter(pl.col("daily_return") == pl.col("daily_return").max())
    worst_day = daily_change.filter(pl.col("daily_return") == pl.col("daily_return").min())
    
    # 3. Monthly averages
    monthly_avg = df.with_columns(
        pl.col("date").dt.strftime("%Y-%m").alias("month")
    ).group_by("month").agg(
        pl.col("price").mean().alias("avg_price"),
        pl.col("volume").mean().alias("avg_volume")
    ).sort("month")
    
    # 4. Volatility (standard deviation)
    volatility = df.select(pl.col("price").std()).item()
    
    # 5. Average daily volume
    avg_volume = df.select(pl.col("volume").mean()).item()
    
    return {
        "total_return": total_return,
        "best_day": best_day,
        "worst_day": worst_day,
        "monthly_avg": monthly_avg,
        "volatility": volatility,
        "avg_volume": avg_volume
    }


# --- PANDAS VERSION (for comparison) ---
def analyze_with_pandas(df_polars):
    """Same analysis but with Pandas"""
    df = df_polars.to_pandas()
    
    # 1. Total return
    first_price = df["price"].iloc[0]
    last_price = df["price"].iloc[-1]
    total_return = ((last_price - first_price) / first_price) * 100
    
    # 2. Best and worst day
    df["daily_return"] = df["price"].pct_change() * 100
    best_day = df[df["daily_return"] == df["daily_return"].max()]
    worst_day = df[df["daily_return"] == df["daily_return"].min()]
    
    # 3. Monthly averages
    df["month"] = pd.to_datetime(df["date"]).dt.to_period("M")
    monthly_avg = df.groupby("month").agg({
        "price": "mean",
        "volume": "mean"
    }).reset_index()
    
    # 4. Volatility
    volatility = df["price"].std()
    
    # 5. Average daily volume
    avg_volume = df["volume"].mean()
    
    return {
        "total_return": total_return,
        "best_day": best_day,
        "worst_day": worst_day,
        "monthly_avg": monthly_avg,
        "volatility": volatility,
        "avg_volume": avg_volume
    }


# --- MAIN BENCHMARK ---
def main():
    print("📊 Stock Portfolio Analyzer - Polars vs Pandas\n")
    print("=" * 60)
    
    # Create data
    df = create_sample_data()
    print(f"Dataset: {len(df)} rows of stock data\n")
    
    # Benchmark Polars
    print("⚡ Running Polars analysis...")
    start = time.time()
    polars_results = analyze_with_polars(df)
    polars_time = time.time() - start
    
    # Benchmark Pandas
    print("🐼 Running Pandas analysis...")
    start = time.time()
    pandas_results = analyze_with_pandas(df)
    pandas_time = time.time() - start
    
    # Print results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"\n📈 Total Return: {polars_results['total_return']:.2f}%")
    print(f"📊 Volatility: ${polars_results['volatility']:.2f}")
    print(f"💰 Avg Daily Volume: {polars_results['avg_volume']:,.0f}")
    
    print(f"\n🟢 Best Day:")
    print(polars_results['best_day'].select(['date', 'daily_return']))
    
    print(f"\n🔴 Worst Day:")
    print(polars_results['worst_day'].select(['date', 'daily_return']))
    
    print(f"\n📅 Monthly Averages (first 3):")
    print(polars_results['monthly_avg'].head(3))
    
    # Performance comparison
    print("\n" + "=" * 60)
    print("⏱️  PERFORMANCE COMPARISON")
    print("=" * 60)
    print(f"Polars: {polars_time:.4f} seconds")
    print(f"Pandas: {pandas_time:.4f} seconds")
    speedup = pandas_time / polars_time
    print(f"\n🚀 Polars is {speedup:.2f}x FASTER!")
    print("=" * 60)


if __name__ == "__main__":
    main()