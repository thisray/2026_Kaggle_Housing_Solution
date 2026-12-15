"""Mixed-joint Ridge features and the LightGBM model."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy import sparse
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from gbdt_features import row_inputs, inner_ids, zip_average, transform_target, inverse_target, encoded_inputs
from housing_core import TARGET

class MixedBank:
    def __init__(self, alpha=5.):
        self.alpha = alpha

    def matrix(self, d, fit=False):
        x = row_inputs(d)
        columns = ['log_income','OwnerPercent','MedianHomeLengthofResidence','log_rent',
                   'AvgNumberofChildren','AvgNumberofAdults','AvgHouseholdSize',
                   'AvgGenerationsinHousehold','YoungAdultinHouseholdPercent',
                   'SeniorAdultinHouseholdPercent','log_sample','rent_missing']
        categorical = ['State','StateMetro','StateCity','zip2','zip3','zip4']
        if fit:
            self.imputer = SimpleImputer(strategy='median')
            nums = self.imputer.fit_transform(x[columns])
            self.scaler = StandardScaler().fit(nums)
            self.encoders = {c:OneHotEncoder(handle_unknown='ignore',sparse_output=True).fit(x[[c]]) for c in categorical}
            self.income_center = float(x.log_income.mean())
        else:
            nums = self.imputer.transform(x[columns])
        pieces = [sparse.csr_matrix(self.scaler.transform(nums))]
        income = x.log_income.to_numpy()-self.income_center
        for c,scale in zip(categorical,[3.,2.,1.2,1.,1.5,.7]):
            block = self.encoders[c].transform(x[[c]])
            pieces.append(scale*block)
            if c in ['State','StateMetro','StateCity']:
                pieces.append(.5*block.multiply(income[:,None]))
        return sparse.hstack(pieces,format='csr')

    def fit(self, d):
        d = zip_average(d)
        x = self.matrix(d,fit=True)
        self.model = Ridge(alpha=self.alpha,solver='lsqr',tol=1e-6).fit(x,transform_target(d[TARGET],'probit'))
        return self

    def transform(self, d):
        z = self.model.predict(self.matrix(d))
        x = row_inputs(d)
        # The estimated index removes the globally fitted log-income component.
        b = self.model.coef_[0]/self.scaler.scale_[0]
        return pd.DataFrame({'mixed_prediction':inverse_target(z,'probit'),
                             'mixed_latent_price':z-b*(x.log_income.to_numpy()-self.income_center)},index=d.index)

def mixed_predict(fit, queries, alpha, direct=False, encoding='none', target='raw', feature_mode='both'):
    bank = MixedBank(alpha).fit(fit)
    if direct:
        return [bank.transform(q).mixed_prediction.to_numpy() for q in queries]
    ids = inner_ids(fit)
    block = np.empty((len(fit),2))
    for k in range(5):
        bank_rows,rows = np.flatnonzero(ids!=k),np.flatnonzero(ids==k)
        assert not set(fit.Zip.iloc[bank_rows]) & set(fit.Zip.iloc[rows])
        block[rows] = MixedBank(alpha).fit(fit.iloc[bank_rows]).transform(fit.iloc[rows]).to_numpy()
    if encoding == 'none':
        xf_base,xq_base = row_inputs(fit),[row_inputs(q) for q in queries]
    else:
        xf_base,xq_base = encoded_inputs(fit,queries,encoding,alpha=3.)
    xf = pd.concat([xf_base,pd.DataFrame(block,index=fit.index,columns=['mixed_prediction','mixed_latent_price'])],axis=1)
    xq = [pd.concat([x,bank.transform(q)],axis=1) for x,q in zip(xq_base,queries)]
    if feature_mode != 'both':
        remove = 'mixed_latent_price' if feature_mode=='prediction' else 'mixed_prediction'
        xf,xq = xf.drop(columns=remove),[x.drop(columns=remove) for x in xq]
    drop = [c for c in xf.select_dtypes(exclude='number') if c!='State']
    xf,xq = xf.drop(columns=drop),[x.drop(columns=drop) for x in xq]
    for x in [xf]+xq:
        x['State'] = pd.Categorical(x.State,categories=sorted(fit.State.unique()))
    params = dict(objective='cross_entropy' if target=='fraction' else 'regression',learning_rate=.03,num_leaves=31,min_data_in_leaf=20,
                  feature_fraction=.8,bagging_fraction=.8,bagging_freq=1,lambda_l2=3.,
                  verbosity=-1,num_threads=6,seed=1)
    model = lgb.train(params,lgb.Dataset(xf,transform_target(fit[TARGET],target)),1200)
    return [inverse_target(model.predict(x,num_threads=6),target) for x in xq]
