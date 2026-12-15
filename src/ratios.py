"""Household ratio features."""
import numpy as np
import pandas as pd

def add_ratios(x: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    """Household-composition ratios from the official columns."""
    hh = d.AvgHouseholdSize.replace(0, np.nan).to_numpy()
    x = x.copy()
    x['adults_per_person'] = d.AvgNumberofAdults.to_numpy() / hh
    x['children_per_person'] = d.AvgNumberofChildren.to_numpy() / hh
    x['other_per_person'] = (d.AvgHouseholdSize - d.AvgNumberofAdults - d.AvgNumberofChildren).to_numpy() / hh
    x['gen_per_person'] = d.AvgGenerationsinHousehold.to_numpy() / hh
    x['senior_minus_young'] = (d.SeniorAdultinHouseholdPercent - d.YoungAdultinHouseholdPercent).to_numpy()
    x['income_per_person'] = d.AnnualMedianHouseholdIncome.to_numpy() / hh
    x['rent_per_person_income'] = 12 * d.RentIndex.to_numpy() / (d.AnnualMedianHouseholdIncome.to_numpy() / hh)
    return x
