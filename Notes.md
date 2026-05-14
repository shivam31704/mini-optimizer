## Approach

I implemented a simple grid search over all combinations of stop-loss and take-profit values. For each combination, I adjusted the PnL of every trade based on the given rules (stop-loss has priority over take-profit), and then calculated performance metrics like total PnL and Sharpe ratio.

I used basic loops for clarity and numpy arrays for efficient numerical calculations like mean and standard deviation. While building this, I followed a practical “vibe coding” approach — focusing on writing clean, intuitive, and readable code first, and then refining it to ensure correctness and performance.

## Trade-offs

I prioritized readability and simplicity over full vectorization. While the code can be further optimized using advanced numpy techniques, I chose a straightforward approach that is easy to understand and debug. This aligns with the vibe coding mindset of keeping things simple and maintainable rather than over-engineering early.

## If I had more time

* I would optimize the inner loop using numpy vectorization to improve performance.
* I would add more unit tests for edge cases.
* I would structure the code into smaller helper functions for better modularity.
