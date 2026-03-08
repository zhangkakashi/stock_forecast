"""
Visualisation helpers.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.dates import num2date, date2num

from src.config import OUTPUT_DIR, TICKER

# ~2 months of trading days
_LOOKBACK_DAYS = 40


def _build_crosshair(ax, fig, hist_dates_num, hist_prices, all_results, colors):
    """
    Attach a mouse-move handler that draws a vertical crosshair and
    shows each line's price at the cursor's x-position in a tooltip.
    Entries are sorted by price descending.
    """
    # Pre-build lookup arrays
    series = {}
    series["Historical"] = {
        "x": np.array(hist_dates_num),
        "y": np.array(hist_prices, dtype=float),
        "color": "#1f77b4",
    }
    for model_name, (future_dates, future_prices) in all_results.items():
        series[model_name.upper()] = {
            "x": np.array([date2num(d) for d in future_dates]),
            "y": np.array(future_prices, dtype=float),
            "color": colors.get(model_name, "purple"),
        }

    # Crosshair vertical line
    vline = ax.axvline(x=hist_dates_num[0], color="gray", linewidth=0.8,
                       alpha=0.6, visible=False)

    # Pre-create annotation objects for tooltip lines
    # Max: 1 header + 1 separator + N series
    max_lines = len(series) + 2
    annots = []
    for _ in range(max_lines):
        a = ax.annotate("", xy=(0, 0), xytext=(0, 0),
                         textcoords="offset points",
                         fontsize=11, family="monospace", fontweight="bold",
                         visible=False, zorder=201)
        annots.append(a)


    def on_move(event):
        if event.inaxes != ax:
            vline.set_visible(False)
            for a in annots:
                a.set_visible(False)
            fig.canvas.draw_idle()
            return

        x_cursor = event.xdata
        vline.set_xdata([x_cursor])
        vline.set_visible(True)

        # Collect visible series
        entries = []
        for name, s in series.items():
            idx = np.argmin(np.abs(s["x"] - x_cursor))
            dist = abs(s["x"][idx] - x_cursor)
            if dist < 2.0:
                entries.append((name, float(s["y"][idx]), s["color"]))

        if not entries:
            vline.set_visible(False)
            for a in annots:
                a.set_visible(False)
            fig.canvas.draw_idle()
            return

        # Sort by price descending
        entries.sort(key=lambda e: e[1], reverse=True)

        cursor_date = num2date(x_cursor).strftime("%Y-%m-%d")

        # Decide offset direction
        xlim = ax.get_xlim()
        x_frac = (x_cursor - xlim[0]) / (xlim[1] - xlim[0])
        if x_frac > 0.5:
            x_off = -260
        else:
            x_off = 25

        line_h = 20
        total = len(entries) + 2
        y_top = 20 + (total - 1) * line_h

        # Header (black)
        annots[0].xy = (x_cursor, event.ydata)
        annots[0].set_text(f"  {cursor_date}")
        annots[0].set_color("black")
        annots[0].xyann = (x_off, y_top)
        annots[0].set_visible(True)

        # Separator (gray)
        annots[1].xy = (x_cursor, event.ydata)
        annots[1].set_text(f"  {'─' * 28}")
        annots[1].set_color("gray")
        annots[1].set_fontweight("normal")
        annots[1].xyann = (x_off, y_top - line_h)
        annots[1].set_visible(True)

        # Model entries — each in its own color
        for i, (name, price, color) in enumerate(entries):
            ti = i + 2
            annots[ti].xy = (x_cursor, event.ydata)
            annots[ti].set_text(f"  ■ {name:<14}  ${price:>9.2f}")
            annots[ti].set_color(color)
            annots[ti].set_fontweight("bold")
            annots[ti].xyann = (x_off, y_top - (i + 2) * line_h)
            annots[ti].set_visible(True)

        for j in range(total, max_lines):
            annots[j].set_visible(False)


        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", on_move)


def plot_combined_results(dates, actual_full, all_results, lookback_days=_LOOKBACK_DAYS):
    """
    Plot ONE chart that shows recent history + every selected model's
    future predictions (both raw model output and return-adjusted),
    then print a comparison table to the terminal.

    Parameters
    ----------
    dates        : DatetimeIndex for all historical data
    actual_full  : full Close prices (original scale)
    all_results  : dict  { model_name: (future_dates, adjusted, raw, returns, model_base) }
    lookback_days: number of recent trading days to display (default ~2 months)
    """
    colors = {
        "lstm":        "#d62728",       # dark red
        "gru":         "#2ca02c",       # dark green
        "transformer": "#e67e00",       # dark orange
    }
    model_names = list(all_results.keys())
    num_days    = len(next(iter(all_results.values()))[1])

    # ── Build figure ──────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(15, 7))

    if len(model_names) == 1:
        title = f"{TICKER} – {model_names[0].upper()} Future Forecast ({num_days} Days)"
    else:
        title = f"{TICKER} – Model Comparison ({num_days}-Day Forecast)"
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # Recent history (last ~2 months)
    recent_dates  = dates[-lookback_days:]
    recent_prices = actual_full[-lookback_days:]
    ax.plot(recent_dates, recent_prices, color="#1f77b4", linewidth=1.8,
            label="Historical Close")

    ax.axvline(dates[-1], color="gray", linestyle=":", alpha=0.7, label="Forecast Start")

    # ── Build two dicts for crosshair: adjusted prices ────────────────────
    crosshair_results = {}

    # Plot each model's forecast (adjusted line = solid, raw line = dotted)
    for model_name in model_names:
        future_dates, adjusted_prices, raw_prices, _, _ = all_results[model_name]
        color = colors.get(model_name, "purple")

        # Bridge line (adjusted)
        ax.plot([dates[-1], future_dates[0]],
                [actual_full[-1], adjusted_prices[0]],
                color=color, linewidth=1.5, linestyle="--")

        # Adjusted prices (main line)
        ax.plot(future_dates, adjusted_prices, color=color, linewidth=2,
                linestyle="--", marker="o", markersize=4,
                label=f"{model_name.upper()} (adjusted)")

        # Raw model predictions (thin dotted)
        ax.plot(future_dates, raw_prices, color=color, linewidth=1,
                linestyle=":", alpha=0.5,
                label=f"{model_name.upper()} (raw)")

        # Use adjusted prices for crosshair
        crosshair_results[model_name] = (future_dates, adjusted_prices)

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    fig.autofmt_xdate()
    ax.set_ylabel("Price (USD)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)

    # Disable default coordinate display in toolbar
    ax.format_coord = lambda x, y: ""

    # ── Set explicit axis limits BEFORE crosshair ─────────────────────────
    all_plot_dates = list(recent_dates)
    for model_name in model_names:
        future_dates, _, _, _, _ = all_results[model_name]
        all_plot_dates.extend(future_dates)
    x_min = date2num(min(all_plot_dates)) - 1
    x_max = date2num(max(all_plot_dates)) + 1
    ax.set_xlim(x_min, x_max)

    # ── Attach interactive crosshair ──────────────────────────────────────
    hist_dates_num = [date2num(d) for d in recent_dates]
    _build_crosshair(ax, fig, hist_dates_num, recent_prices,
                     crosshair_results, colors)

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, f"{TICKER}_forecast.png")
    plt.savefig(save_path, dpi=150)
    print(f"\n[Visualize] Forecast chart saved → {save_path}")
    plt.show()

    # ── Print comparison table ────────────────────────────────────────────
    first_key    = model_names[0]
    future_dates = all_results[first_key][0]
    last_close   = actual_full[-1]

    print(f"\n── {TICKER} {num_days}-Day Forecast (Last Close: ${last_close:.2f}) ──")
    print()

    for m in model_names:
        _, adjusted, raw, returns, model_base = all_results[m]
        last_date_str = dates[-1].strftime('%Y-%m-%d')

        print(f"  ┌─ {m.upper()} ─────────────────────────────────────────────────────────┐")
        print(f"  │ {'Date':<12} {'Raw Pred':>10} {'Chg%':>8} {'Adjusted':>10} {'vs Close':>10} │")
        print(f"  │ {'─'*12} {'─'*10} {'─'*8} {'─'*10} {'─'*10} │")
        # ── "Today" baseline row ──────────────────────────────────────────
        print(f"  │ {last_date_str:<12}"
              f" ${model_base:>8.2f}"
              f" {'──':>8}"
              f" ${last_close:>8.2f}"
              f" {'baseline':>10}"
              f" │  ← last day")
        print(f"  │ {'─'*12} {'─'*10} {'─'*8} {'─'*10} {'─'*10} │")
        # ── Future rows ───────────────────────────────────────────────────
        for i, d in enumerate(future_dates):
            r_pct  = returns[i] * 100
            adj_p  = adjusted[i]
            raw_p  = raw[i]
            vs_close = ((adj_p / last_close) - 1.0) * 100
            print(f"  │ {d.strftime('%Y-%m-%d'):<12}"
                  f" ${raw_p:>8.2f}"
                  f" {r_pct:>+7.2f}%"
                  f" ${adj_p:>8.2f}"
                  f" {vs_close:>+8.2f}%"
                  f" │")
        print(f"  └{'─'*62}┘")
        print()


