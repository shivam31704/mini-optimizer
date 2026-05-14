"""Mini Optimizer — candidate implementation.

Fill in the `optimize` function below. See README.md for the full spec.

You may add helper functions / classes / modules as needed, but the public
entry point `optimize(...)` must keep the exact signature and return shape
described in the README.
"""

from __future__ import annotations

import pandas as pd
import numpy as np


def optimize(
    trades_df: pd.DataFrame,
    stop_losses: list[float],
    take_profits: list[float],
    top_n: int = 5,
) -> list[dict]:
    """Return the top-N (stop_loss, take_profit) combinations by Sharpe.

    See README.md for:
      - input data schema (trade_id, entry_time, exit_time, pnl, mae, mfe)
      - SL/TP application rules (SL takes priority over TP)
      - Sharpe definition (mean / std, sharpe = 0.0 when degenerate)
      - required result dict keys
      - tie-breaking and deterministic ordering rules
      - edge cases you must handle
    """
    
    # Step 1: Handle edge cases
    if trades_df.empty or not stop_losses or not take_profits:
        return []
    
    # Step 2: Drop rows with NaN in pnl, mae, mfe
    df = trades_df.dropna(subset=['pnl', 'mae', 'mfe']).copy()
    if df.empty:
        return []
    
    # Step 3: Convert columns to numpy arrays for faster access
    pnl_array = df['pnl'].values
    mae_array = df['mae'].values
    mfe_array = df['mfe'].values
    num_trades = len(df)
    
    # Step 4: Loop over each stop_loss and take_profit combination
    results = []
    
    for stop_loss in stop_losses:
        for take_profit in take_profits:
            # Create adjusted_pnl for this combination
            adjusted_pnl = np.zeros(num_trades)
            stopped_out = 0
            took_profit = 0
            
            # Apply rules for each trade
            for i in range(num_trades):
                mae = mae_array[i]
                mfe = mfe_array[i]
                original_pnl = pnl_array[i]
                
                # Rule 1: Stop-loss has priority
                if mae >= stop_loss:
                    adjusted_pnl[i] = -stop_loss
                    stopped_out += 1
                # Rule 2: Take-profit (only if SL didn't trigger)
                elif mfe >= take_profit:
                    adjusted_pnl[i] = take_profit
                    took_profit += 1
                # Rule 3: Neither triggered, use original pnl
                else:
                    adjusted_pnl[i] = original_pnl
            
            # Step 5: Compute metrics
            total_pnl = float(np.sum(adjusted_pnl))
            mean_pnl = np.mean(adjusted_pnl)
            std_pnl = np.std(adjusted_pnl, ddof=0)  # population std
            
            # Calculate Sharpe ratio
            if std_pnl == 0 or num_trades <= 1:
                sharpe = 0.0
            else:
                sharpe = mean_pnl / std_pnl
            
            # Step 6: Store result in dictionary
            result_dict = {
                "stop_loss": float(stop_loss),
                "take_profit": float(take_profit),
                "sharpe": float(sharpe),
                "total_pnl": float(total_pnl),
                "stopped_out": int(stopped_out),
                "took_profit": int(took_profit),
            }
            results.append(result_dict)
    
    # Step 7: Sort results by sharpe (desc), then total_pnl (desc), then (stop_loss, take_profit) (asc)
    results.sort(
        key=lambda x: (-x["sharpe"], -x["total_pnl"], x["stop_loss"], x["take_profit"])
    )
    
    # Step 8: Return top_n results
    return results[:top_n]
