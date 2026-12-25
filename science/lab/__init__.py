"""The laboratory: four rules for prices in the same markets, with the same shoppers, costs and other shops.

totals = [lab.run(strategy, market, 26, Rules()) for market in LAB_MARKETS for strategy in lab.STRATEGIES]
lab.summary(totals)  # in the shape of LabResult in thaman/contract/lab.py
"""

from science.lab.race import run
from science.lab.strategies import STRATEGIES
from science.lab.summary import summary

__all__ = ["STRATEGIES", "run", "summary"]
