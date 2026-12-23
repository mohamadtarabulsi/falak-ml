# Read what option prices expect

Prices of options say how far the market expects a price to move, how much people
pay for insurance against a fall, and which quotes must be wrong.

```sh
python -m pip install "falak-ml[options]"
falak-ml options chain.csv
```

The file needs one row per contract: strike, expiry, call or put, and bid and ask
or a last price. It works for shares, indexes, futures and coins. Codes such as
`SPY261218C00600000` or `BTC-25DEC26-100000-C` are enough to name a contract. Open
interest adds the part about dealers.

If the file doesn't say when the prices were quoted, add `--on 2026-12-18`. The
price of the underlying is worked out from calls and puts if it is missing.

## In Python

These prices are made with a known volatility: 20% in the middle, and more for
lower strikes.

```python
import numpy as np
import pandas as pd
from scipy import stats

from falak_ml import markets

spot, rate, years = 600, 0.04, 28 / 365
strike = np.arange(540.0, 661, 5)
ahead = spot * np.exp(rate * years)
vol = 0.20 - 0.4 * np.log(strike / ahead)
high = (np.log(ahead / strike) + vol**2 * years / 2) / (vol * years**0.5)
low = high - vol * years**0.5
call = ahead * stats.norm.cdf(high) - strike * stats.norm.cdf(low)
call = call * np.exp(-rate * years)
put = call - (ahead - strike) * np.exp(-rate * years)

chain = pd.DataFrame(
    {
        "strike": np.tile(strike, 2),
        "type": np.repeat(["call", "put"], len(strike)),
        "expiration": "2027-01-15",
        "quote_date": "2026-12-18",
        "underlying_price": spot,
        "bid": np.concatenate([call, put]) * 0.99,
        "ask": np.concatenate([call, put]) * 1.01,
        "open_interest": np.repeat([1000, 2500], len(strike)),
    }
)
found = markets.read_options(chain)
print(found.report())
```

```text
The price is 600.00. The options expect these moves:
- In 28 days: about ±5.7%, so between 569.41 and 636.12 two times out of three. Volatility 20% per year.

What else they say:
- Protection against a fall costs more than against a rise: 3.0 points of volatility at the first expiry.
- Dealers would trade about 101.0 million with each move of 1%, which amplifies it. This rests on who holds what, which is a guess.
- 2.50 puts are open for each call.

The quotes:
- 50 of 50 contracts are usable.

What was assumed:
- The price for later comes from calls and puts with the same strike.
- Interest is 4.0% per year.
- Options are valued as European ones. Shares pay American ones, whose puts are worth a little more.
- The chances are those that prices imply. They include the premium that insurance costs, so big falls are rarer than they say.
- A contract is for 100 units. Customers are taken to sell calls and buy puts, and dealers to hold the other side.
```

`found.contracts` has the volatility, the Greeks and the problem of each quote.
`found.expiries` has the expected moves and `found.strikes` the gamma of the
dealers.

## What the numbers mean

- **Expected move.** The price should stay within it two times out of three if the
  market is right. Options cost more than that on average, because they are
  insurance.
- **Protection against a fall.** The volatility of the put with a delta of -0.25
  minus that of the call with a delta of 0.25.
- **chance_above.** The chance to end above the strike that the prices imply. It
  uses how the volatility changes along the strikes.
- **Contradictions.** Two or three quotes that let somebody earn money without any
  risk, bought at the ask and sold at the bid. At least one of them is wrong or
  old. They are left out of the other numbers.
- **Dealers.** The gamma of all open contracts, if customers sold the calls and
  bought the puts. Nobody publishes who holds what, so treat this as a guess.
- **hurts_least.** The price at expiry at which all options together pay the
  least. It describes the open contracts and isn't a forecast.

## Limits

- Options are valued as European ones. For American puts, and calls just before a
  dividend, the volatility comes out a little too high.
- Contracts deep in the money barely react to volatility, so theirs is uncertain.
  The numbers per expiry use the other ones.
- It says what the market expects, not if the market is right. To test a strategy,
  use [skill or luck](check-strategy.md).

The volatility comes from [Falak
Options](https://github.com/mohamadtarabulsi/falak-options), our library for
option prices. It also has American options, Heston's model and stress tests.
