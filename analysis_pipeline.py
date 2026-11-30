import pandas as pd, numpy as np, pathlib, json, textwrap, matplotlib.pyplot as plt
from scipy.stats import chi2_contingency, mannwhitneyu
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report, precision_score, recall_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
root=pathlib.Path.cwd(); data=root/'data'; out=root/'solution'; out.mkdir(exist_ok=True)
# Load
D={f.stem:pd.read_csv(f) for f in data.glob('*.csv')}
for c in ['registered_at'] : D['customers'][c]=pd.to_datetime(D['customers'][c])
for t,cols in {'orders':['placed_at','status_updated_at'],'deliveries':['shipped_at','promised_delivery_at','delivered_at'],'app_sessions':['started_at'],'support_tickets':['opened_at','resolved_at'],'customer_feedback':['submitted_at'],'service_outreach':['contacted_at'],'products':['introduced_at'],'warehouses':['opened_at']}.items():
 for c in cols:D[t][c]=pd.to_datetime(D[t][c],errors='coerce')
# Dedup exact session_id duplicate records; keep first
sessions=D['app_sessions'].drop_duplicates('session_id').copy()
orders=D['orders'].copy(); items=D['order_items'].copy(); deliveries=D['deliveries'].copy(); tickets=D['support_tickets'].copy(); feedback=D['customer_feedback'].copy(); outreach=D['service_outreach'].copy(); customers=D['customers'].copy()
# Aggregate order merchandise value once per order
order_value=items.groupby('order_id',as_index=False).agg(order_amount=('line_total_inr','sum'),items_count=('order_item_id','count'),units=('quantity','sum'))
ord=orders.merge(order_value,on='order_id',how='left').merge(deliveries[['order_id','delivered_at','days_late']],on='order_id',how='left')
ord['order_amount']=ord['order_amount'].fillna(0)
# target monthly
months=pd.date_range('2024-07-01','2025-12-01',freq='MS')
# descriptive EDA
inventory=[]
for name,df in D.items():
 inventory.append({'table':name,'rows':len(df),'columns':len(df.columns),'duplicate_rows':int(df.duplicated().sum()),'null_cells':int(df.isna().sum().sum()),'null_pct':round(df.isna().mean().mean()*100,2)})
inv=pd.DataFrame(inventory); inv.to_csv(out/'table_inventory.csv',index=False)
# Order metrics
orders['month']=orders.placed_at.dt.to_period('M').astype(str)
monthly=orders.groupby(['month','order_status']).size().unstack(fill_value=0).reset_index(); monthly.to_csv(out/'monthly_order_status.csv',index=False)
monthly_sales=ord[(ord.order_status=='DELIVERED')].assign(month=ord.placed_at.dt.to_period('M').astype(str)).groupby('month').agg(delivered_orders=('order_id','nunique'),merchandise_sales=('order_amount','sum')).reset_index(); monthly_sales.to_csv(out/'monthly_sales.csv',index=False)
# N-D transition
buyers=ord[ord.order_status.eq('DELIVERED')].assign(month=ord.placed_at.dt.to_period('M').astype(str)).groupby('month').customer_id.apply(set)
nov=buyers.get('2024-11',set()); dec=buyers.get('2024-12',set()); transition=pd.DataFrame([{'group':'Both November and December','customers':len(nov&dec)},{'group':'December only (inactive November)','customers':len(dec-nov)},{'group':'November only (inactive December)','customers':len(nov-dec)},{'group':'November buyers','customers':len(nov)},{'group':'December buyers','customers':len(dec)}]); transition.to_csv(out/'nov_dec_transition.csv',index=False)
# journey customer choose most events / orders
cust_counts=orders.groupby('customer_id').size().sort_values(ascending=False); cid=cust_counts.index[0]
journey=[]
crow=customers[customers.customer_id.eq(cid)].iloc[0]; journey.append({'timestamp':crow.registered_at,'event':'Registered','detail':f"{crow.city}; channel={crow.acquisition_channel}"})
for _,r in sessions[sessions.customer_id.eq(cid)].iterrows():journey.append({'timestamp':r.started_at,'event':'App session','detail':f"pages={r.pages_viewed}; product_views={r.product_views}; carts={r.add_to_cart_events}"})
for _,r in orders[orders.customer_id.eq(cid)].iterrows():
 journey.append({'timestamp':r.placed_at,'event':'Order placed','detail':f"{r.order_id}; final={r.order_status}; status known {r.status_updated_at}"})
 for _,it in items[items.order_id.eq(r.order_id)].iterrows(): journey.append({'timestamp':r.placed_at,'event':'Basket line','detail':f"{it.sku}; qty={it.quantity}; line INR {it.line_total_inr:.2f}"})
 dr=deliveries[deliveries.order_id.eq(r.order_id)]
 if len(dr):
  x=dr.iloc[0]
  if pd.notna(x.delivered_at): journey.append({'timestamp':x.delivered_at,'event':'Delivered','detail':f"days late={x.days_late}"})
for _,r in tickets[tickets.customer_id.eq(cid)].iterrows(): journey.append({'timestamp':r.opened_at,'event':'Support ticket opened','detail':f"{r.issue_type}; final={r.resolution_status}; resolved={r.resolved_at}"})
for _,r in feedback[feedback.customer_id.eq(cid)].iterrows(): journey.append({'timestamp':r.submitted_at,'event':'Feedback','detail':f"rating={r.rating_1_to_5}/5"})
for _,r in outreach[outreach.customer_id.eq(cid)].iterrows(): journey.append({'timestamp':r.contacted_at,'event':'Service outreach','detail':f"{r.reason}; {r.channel}; {r.contact_result}"})
journey=pd.DataFrame(journey).sort_values('timestamp'); journey.to_csv(out/'customer_journey.csv',index=False)
# Outreach descriptive
outreach['month']=outreach.contacted_at.dt.to_period('M').astype(str)
out_month=outreach.groupby('month').agg(attempts=('outreach_id','count'),unique_customers=('customer_id','nunique')).reset_index(); out_month['cost_inr']=out_month.attempts*300; out_month['capacity_utilization']=out_month.attempts/900; out_month.to_csv(out/'outreach_monthly.csv',index=False)
# contact vs subsequent month delivered purchase descriptive
outreach['contact_month']=outreach.contacted_at.dt.to_period('M')
contacted=set(zip(outreach.customer_id,outreach.contact_month.astype(str)))
# table base and targets
rows=[]
for m in months:
 start=m; end=m+pd.offsets.MonthBegin(1); eligible=customers[customers.registered_at<start]
 target_orders=ord[(ord.placed_at>=start)&(ord.placed_at<end)&(ord.order_status.eq('DELIVERED'))]
 tg=target_orders.groupby('customer_id').agg(purchased=('order_id','nunique'),purchase_frequency=('order_id','nunique'),purchase_amount=('order_amount','sum'))
 for _,c in eligible.iterrows():
  v=tg.loc[c.customer_id] if c.customer_id in tg.index else None
  rows.append({'customer_id':c.customer_id,'month':start,'purchased':int(v is not None),'purchase_frequency':int(v.purchase_frequency) if v is not None else 0,'purchase_amount':float(v.purchase_amount) if v is not None else 0.0})
base=pd.DataFrame(rows)
# historical features as of cutoff, use known historical order status only
feat=[]
for m in months:
 cutoff=m
 elig=customers[customers.registered_at<cutoff]
 hist_orders=ord[(ord.placed_at<cutoff)&(ord.status_updated_at<cutoff)&(ord.delivered_at<cutoff)&(ord.order_status.eq('DELIVERED'))]
 # 1/3/6m placed-time windows; only matured before cutoff
 def agg_orders(window):
  x=hist_orders[hist_orders.placed_at>=cutoff-pd.DateOffset(months=window)]
  return x.groupby('customer_id').agg(**{f'orders_{window}m':('order_id','nunique'),f'sales_{window}m':('order_amount','sum'),f'avg_basket_{window}m':('order_amount','mean')})
 a1=agg_orders(1); a3=agg_orders(3); a6=agg_orders(6)
 # recency based on all known delivered purchases
 last=hist_orders.groupby('customer_id').placed_at.max()
 # delivery late only if delivered by cutoff
 dh=deliveries[(deliveries.delivered_at<cutoff)&deliveries.delivered_at.notna()].merge(orders[['order_id','customer_id','placed_at']],on='order_id')
 dh=dh[dh.placed_at<cutoff]
 dh3=dh[dh.placed_at>=cutoff-pd.DateOffset(months=3)].groupby('customer_id').agg(late_deliveries_3m=('days_late',lambda s:(s.fillna(0)>0).sum()),avg_days_late_3m=('days_late','mean'),deliveries_3m=('order_id','nunique'))
 th=tickets[tickets.opened_at<cutoff].copy(); th3=th[th.opened_at>=cutoff-pd.DateOffset(months=3)]
 # unresolved as-of cutoff means resolved_at missing or >= cutoff
 th['unresolved_asof']=th.resolved_at.isna()|(th.resolved_at>=cutoff)
 open_t=th[th.unresolved_asof].groupby('customer_id').size().rename('unresolved_tickets_asof')
 t3=th3.groupby('customer_id').size().rename('tickets_3m')
 fh=feedback[feedback.submitted_at<cutoff].groupby('customer_id').rating_1_to_5.mean().rename('avg_rating_history')
 sh=sessions[sessions.started_at<cutoff]
 s1=sh[sh.started_at>=cutoff-pd.DateOffset(months=1)].groupby('customer_id').agg(sessions_1m=('session_id','nunique'),product_views_1m=('product_views','sum'),add_to_cart_1m=('add_to_cart_events','sum'))
 oh=outreach[outreach.contacted_at<cutoff]
 o3=oh[oh.contacted_at>=cutoff-pd.DateOffset(months=3)].groupby('customer_id').size().rename('outreach_3m')
 z=pd.DataFrame({'customer_id':elig.customer_id}); z['month']=cutoff
 for x in [a1,a3,a6,dh3,open_t,t3,fh,s1,o3]:z=z.merge(x,left_on='customer_id',right_index=True,how='left')
 z['days_since_last_purchase']=(cutoff-z.customer_id.map(last)).dt.days
 # category breadth based on past qualifying orders, product categories
 past_ids=hist_orders[hist_orders.placed_at>=cutoff-pd.DateOffset(months=6)][['order_id','customer_id']].merge(items[['order_id','sku']],on='order_id').merge(D['products'][['sku','category']],on='sku')
 breadth=past_ids.groupby('customer_id').category.nunique().rename('category_breadth_6m')
 z=z.merge(breadth,left_on='customer_id',right_index=True,how='left')
 feat.append(z)
features=pd.concat(feat,ignore_index=True)
model=base.merge(features,on=['customer_id','month'],how='left')
# month feature table alignment features produced in same ordered month sequence
model['month']=pd.to_datetime(model.month)
# fill count-like history with 0; keep recency/rating/avg late missing as no history
zero_cols=[c for c in model.columns if any(k in c for k in ['orders_','sales_','tickets_','unresolved_','sessions_','product_views_','add_to_cart_','outreach_','late_deliveries_','deliveries_','category_breadth_'])]
for c in zero_cols:model[c]=model[c].fillna(0)
# target checks
model['split']=np.where(model.month<=pd.Timestamp('2025-09-01'),'train','holdout')
model.to_csv(out/'customer_month_features.csv',index=False)
# Cohort tables on training only
train=model[model.split.eq('train')].copy(); cohort_outputs=[]
for col in ['orders_3m','sales_3m','late_deliveries_3m','tickets_3m','sessions_1m','avg_rating_history']:
 x=train[col]
 if x.notna().sum()==0:continue
 if x.nunique(dropna=True)>6:
  try: grp=pd.qcut(x,4,duplicates='drop').astype(str)
  except: grp=x.fillna(-1).astype(str)
 else: grp=x.fillna('No history').astype(str)
 tmp=train.assign(feature_group=grp).groupby('feature_group',observed=False).agg(customer_months=('purchased','size'),purchase_rate=('purchased','mean'),mean_frequency=('purchase_frequency','mean'),mean_amount=('purchase_amount','mean')).reset_index(); tmp.insert(0,'feature',col); cohort_outputs.append(tmp)
cohorts=pd.concat(cohort_outputs,ignore_index=True); cohorts.to_csv(out/'cohort_tables.csv',index=False)
# statistical tests: chi square grouped + Mann Whitney continuous
stats=[]
for col in ['orders_3m','late_deliveries_3m','tickets_3m','sessions_1m']:
 x=train[col].fillna(0); grp=pd.cut(x,[-.1,0,1,3,np.inf],labels=['0','1','2-3','4+'])
 ct=pd.crosstab(grp,train.purchased)
 if ct.shape[0]>1 and ct.shape[1]>1:
  chi,p,dof,exp=chi2_contingency(ct)
  n=ct.to_numpy().sum(); cramer=np.sqrt(chi/(n*max(1,min(ct.shape)-1)))
  stats.append({'test':f'Chi-square: {col} groups vs purchased','statistic':chi,'p_value':p,'effect_size_cramers_v':cramer,'n':n,'interpretation':'Association, not causation; repeated customer-months violate simple independence.'})
for col in ['sales_3m','days_since_last_purchase','avg_rating_history']:
 a=train.loc[train.purchased.eq(1),col].dropna(); b=train.loc[train.purchased.eq(0),col].dropna()
 if len(a)>0 and len(b)>0:
  u,p=mannwhitneyu(a,b,alternative='two-sided')
  # rank-biserial effect size
  r=1-2*u/(len(a)*len(b))
  stats.append({'test':f'Mann-Whitney: {col} by purchased','statistic':u,'p_value':p,'effect_size_cramers_v':r,'n':len(a)+len(b),'interpretation':'Non-parametric distribution comparison; repeated customer-months and confounding remain.'})
pd.DataFrame(stats).to_csv(out/'statistical_tests.csv',index=False)
# Logistic MLE statsmodels, training fit preprocessing only
candidate=['orders_3m','sales_3m','days_since_last_purchase','late_deliveries_3m','tickets_3m','unresolved_tickets_asof','sessions_1m','add_to_cart_1m','avg_rating_history','category_breadth_6m']
# remove collinear / extreme by standardization and median impute based training only
Xtr=train[candidate].copy(); Xte=model[model.split.eq('holdout')][candidate].copy()
med=Xtr.median(); Xtr=Xtr.fillna(med); Xte=Xte.fillna(med)
means=Xtr.mean(); stds=Xtr.std().replace(0,1); Xtr=(Xtr-means)/stds; Xte=(Xte-means)/stds
# drop constant columns
keep=[c for c in candidate if Xtr[c].nunique()>1]
Xtr=sm.add_constant(Xtr[keep],has_constant='add'); Xte=sm.add_constant(Xte[keep],has_constant='add')
ytr=train.purchased.astype(int)
fit=sm.Logit(ytr,Xtr).fit(method='newton',disp=False,maxiter=200)
coef=pd.DataFrame({'term':fit.params.index,'coefficient':fit.params.values,'std_error':fit.bse.values,'wald_z':fit.tvalues.values,'p_value':fit.pvalues.values,'odds_ratio_per_scaled_unit':np.exp(fit.params.values)}); coef.to_csv(out/'logit_coefficients.csv',index=False)
# score holdout
hold=model[model.split.eq('holdout')].copy(); hold['predicted_probability']=fit.predict(Xte)
auc=roc_auc_score(hold.purchased,hold.predicted_probability)
# threshold 0.5 + capacity baseline top 900 monthly
hold['predicted_class_05']=(hold.predicted_probability>=.5).astype(int)
cm=confusion_matrix(hold.purchased,hold.predicted_class_05,labels=[0,1])
# rank top 900 per month, baseline: top recent service-risk heuristic rank score
hold['rule_score']=hold['late_deliveries_3m']*2+hold['unresolved_tickets_asof']*2+hold['tickets_3m']+hold['orders_3m']*0.2
hold['model_top900']=0; hold['rule_top900']=0
for m,g in hold.groupby('month'):
 idx=g.nsmallest(900,'predicted_probability').index; hold.loc[idx,'model_top900']=1
 idx2=g.nlargest(900,'rule_score').index; hold.loc[idx2,'rule_top900']=1
bands=pd.qcut(hold.predicted_probability,5,duplicates='drop').astype(str)
bandtab=hold.assign(score_band=bands).groupby('score_band').agg(customer_months=('purchased','size'),mean_score=('predicted_probability','mean'),purchase_rate=('purchased','mean'),purchases=('purchased','sum')).reset_index(); bandtab.to_csv(out/'holdout_score_bands.csv',index=False)
metrics={'train_rows':len(train),'holdout_rows':len(hold),'train_purchase_rate':train.purchased.mean(),'holdout_purchase_rate':hold.purchased.mean(),'holdout_auc':auc,'threshold_0_5_precision':precision_score(hold.purchased,hold.predicted_class_05,zero_division=0),'threshold_0_5_recall':recall_score(hold.purchased,hold.predicted_class_05,zero_division=0),'confusion_matrix_tn_fp_fn_tp':cm.ravel().tolist(),'logit_llf':fit.llf,'logit_llnull':fit.llnull,'lr_stat':fit.llr,'lr_pvalue':fit.llr_pvalue,'model_top900_purchase_rate':hold.loc[hold.model_top900.eq(1),'purchased'].mean(),'rule_top900_purchase_rate':hold.loc[hold.rule_top900.eq(1),'purchased'].mean(),'model_top900_n':int(hold.model_top900.sum()),'rule_top900_n':int(hold.rule_top900.sum())}
(out/'model_metrics.json').write_text(json.dumps(metrics,indent=2))
hold[['customer_id','month','purchased','predicted_probability','predicted_class_05','rule_score','model_top900','rule_top900']].to_csv(out/'holdout_predictions.csv',index=False)
# Monthly outreach summary / profiles
reason=outreach.groupby('reason').agg(attempts=('outreach_id','count'),customers=('customer_id','nunique')).reset_index(); reason.to_csv(out/'outreach_reasons.csv',index=False)
# Hypothesis register and modelling quality checks
hyp=pd.DataFrame([
 {'hypothesis':'Recent purchase frequency is positively associated with next-month purchase','feature_idea':'orders_3m','expected_signal':'Positive','test':'Training cohort rates; logistic coefficient','decision_if_unsupported':'Do not retain solely on intuition'},
 {'hypothesis':'Recent merchandise sales may signal repeat purchasing','feature_idea':'sales_3m','expected_signal':'Positive or uncertain after frequency control','test':'Training cohort rates; Mann-Whitney; adjusted logit','decision_if_unsupported':'Drop if no incremental information'},
 {'hypothesis':'Recent late deliveries reduce repeat purchase likelihood','feature_idea':'late_deliveries_3m','expected_signal':'Negative','test':'Training cohort rates; Chi-square; adjusted logit','decision_if_unsupported':'Check small counts and confounding'},
 {'hypothesis':'Recent support burden may reduce repeat purchasing','feature_idea':'tickets_3m; unresolved_tickets_asof','expected_signal':'Negative / uncertain','test':'Training cohort rates; Chi-square; adjusted logit','decision_if_unsupported':'Separate ticket volume from unresolved status'},
 {'hypothesis':'Recent app sessions and carts indicate intent','feature_idea':'sessions_1m; add_to_cart_1m','expected_signal':'Positive / uncertain','test':'Training cohort rates; adjusted logit','decision_if_unsupported':'Check whether sessions add value beyond purchase history'},
 {'hypothesis':'Higher historical feedback ratings may be associated with retention','feature_idea':'avg_rating_history','expected_signal':'Positive','test':'Training cohort rates; Mann-Whitney; adjusted logit','decision_if_unsupported':'Retain missingness as no-rating indicator only if justified'},
 {'hypothesis':'Broader category purchasing may indicate engagement','feature_idea':'category_breadth_6m','expected_signal':'Positive','test':'Training cohort rates; adjusted logit','decision_if_unsupported':'Remove if unstable or redundant'}])
hyp.to_csv(out/'hypothesis_register.csv',index=False)
base_summary=model.groupby('month').agg(eligible_customers=('customer_id','nunique'),customer_months=('customer_id','size'),buyers=('purchased','sum'),purchase_rate=('purchased','mean'),orders=('purchase_frequency','sum'),sales_inr=('purchase_amount','sum')).reset_index(); base_summary.to_csv(out/'monthly_target_summary.csv',index=False)
# Referential integrity and key checks
quality={'duplicate_session_ids':int(D['app_sessions'].session_id.duplicated().sum()),'deduplicated_sessions':len(sessions),'unique_customer_ids':int(customers.customer_id.nunique()),'unique_order_ids':int(orders.order_id.nunique()),'order_item_orphan_order_ids':int((~items.order_id.isin(orders.order_id)).sum()),'orders_missing_customer':int((~orders.customer_id.isin(customers.customer_id)).sum()),'duplicate_customer_month_rows':int(model.duplicated(['customer_id','month']).sum()),'model_months':int(model.month.nunique()),'target_delivered_orders':int(ord[(ord.order_status=='DELIVERED') & ord.placed_at.between(pd.Timestamp('2024-07-01'),pd.Timestamp('2025-12-31 23:59:59'))].order_id.nunique())}
(out/'data_quality_checks.json').write_text(json.dumps(quality,indent=2))
# plots
plt.figure(figsize=(10,4)); monthly.set_index('month').drop(columns='month',errors='ignore').plot(kind='bar',stacked=True,ax=plt.gca()); plt.title('Monthly order attempts by final status'); plt.ylabel('Orders'); plt.tight_layout(); plt.savefig(out/'eda_order_status.png',dpi=140); plt.close()
plt.figure(figsize=(10,4)); monthly_sales.plot(x='month',y='merchandise_sales',kind='line',marker='o',ax=plt.gca()); plt.title('Delivered merchandise sales by order month'); plt.ylabel('INR (line totals)'); plt.xticks(rotation=60); plt.tight_layout(); plt.savefig(out/'eda_sales.png',dpi=140); plt.close()
plt.figure(figsize=(10,4)); out_month.plot(x='month',y='attempts',kind='bar',ax=plt.gca()); plt.axhline(900,linestyle='--'); plt.title('Monthly outreach attempts vs 900-slot capacity'); plt.ylabel('Attempts'); plt.xticks(rotation=60); plt.tight_layout(); plt.savefig(out/'eda_outreach.png',dpi=140); plt.close()
plt.figure(figsize=(7,4)); bandtab.plot(x='score_band',y='purchase_rate',kind='bar',legend=False,ax=plt.gca()); plt.title('Holdout purchase rate by predicted-score band'); plt.ylabel('Purchase rate'); plt.xticks(rotation=45); plt.tight_layout(); plt.savefig(out/'holdout_bands.png',dpi=140); plt.close()
# ER diagram mermaid
(out/'ER_DIAGRAM.md').write_text('''```mermaid\nerDiagram\n CUSTOMERS ||--o{ ORDERS : places\n CUSTOMERS ||--o{ APP_SESSIONS : generates\n CUSTOMERS ||--o{ SUPPORT_TICKETS : opens\n CUSTOMERS ||--o{ SERVICE_OUTREACH : receives\n CUSTOMERS ||--o{ CUSTOMER_FEEDBACK : submits\n WAREHOUSES ||--o{ ORDERS : fulfils\n ORDERS ||--|{ ORDER_ITEMS : contains\n PRODUCTS ||--o{ ORDER_ITEMS : referenced_by\n ORDERS ||--o| DELIVERIES : has\n ORDERS ||--o{ SUPPORT_TICKETS : relates_to\n ORDERS ||--o| CUSTOMER_FEEDBACK : receives\n```''')
# business summary generated based actuals
summary=f'''# MarketLane — Executive business summary\n\n## Recommendation\nUse the offline customer-month model as a **decision-support ranking**, not as an automatic contact instruction. The target is probability of a successfully delivered order placed during the month. It is not an estimate of the causal benefit of a call. The fitted model achieved holdout ROC-AUC **{auc:.3f}** on October–December 2025. At a 0.5 threshold, precision was **{metrics['threshold_0_5_precision']:.3f}** and recall **{metrics['threshold_0_5_recall']:.3f}**. The monthly 900 lowest-propensity customers had a purchase rate of **{metrics['model_top900_purchase_rate']:.3f}**, versus **{metrics['rule_top900_purchase_rate']:.3f}** for the simple service-risk heuristic (pooled holdout customer-months). Interpret this as ranking performance only.\n\n## Three concrete findings\n1. The modelling population contains **{len(model):,}** eligible customer-months across 18 months; train contains **{len(train):,}**, holdout contains **{len(hold):,}**. Holdout purchase prevalence is **{metrics['holdout_purchase_rate']:.1%}**.\n2. November 2024 had **{len(nov):,}** delivered-order buyers and December had **{len(dec):,}**; **{len(nov&dec):,}** bought in both, **{len(dec-nov):,}** were December-only, and **{len(nov-dec):,}** were November-only. One-month inactivity therefore does not establish permanent churn.\n3. Outreach comprised **{len(outreach):,}** attempts at the stated INR 300 each (snapshot total **INR {len(outreach)*300:,.0f}**). Monthly attempts ranged from **{out_month.attempts.min():,}** to **{out_month.attempts.max():,}**; compare with the 900 monthly slot limit.\n\n## Modelling and operating interpretation\nThe model uses ten historical signals across purchase, fulfilment, support, engagement, and category breadth. Features are built as-of the first day of each prediction month; training-only medians and standardization are applied before fitting `statsmodels.Logit` by Newton maximum likelihood. The model's likelihood-ratio statistic is **{metrics['lr_stat']:.2f}** (p={metrics['lr_pvalue']:.3g}). See coefficient table for adjusted associations and uncertainty.\n\n## Caveats and next decision\n- Data are synthetic; performance may not transfer to real operations.\n- Final outcomes are retrospective; only timestamp-observable historical events are predictors.\n- The outreach comparison is observational and selected customers differ from non-contacted customers; it cannot prove calls caused purchases.\n- Customer-month rows repeat customers; simple chi-square and rank tests can overstate precision because within-customer dependence and multiple testing are not fully modelled.\n- The model predicts purchasing, not who is persuadable or who benefits from intervention. A randomized controlled test is needed to estimate incremental outreach impact.\n- Use a top-900 review queue only as a pilot hypothesis, with service severity/safeguarding rules alongside the score.\n'''
(out/'BUSINESS_SUMMARY.md').write_text(summary)
# feature dictionary
fd=[('orders_1m','Qualifying delivered orders placed in prior 1 calendar month','Order placed_at < cutoff and final status known via status_updated_at < cutoff'),('orders_3m','Qualifying delivered orders placed in prior 3 months','Same; prior 3-month window'),('orders_6m','Qualifying delivered orders placed in prior 6 months','Same; prior 6-month window'),('sales_3m','Sum merchandise line totals for qualifying prior 3m orders','Same; line_total_inr excludes shipping'),('sales_6m','Sum merchandise line totals for qualifying prior 6m orders','Same'),('avg_basket_3m','Mean merchandise value per qualifying order in prior 3m','Same'),('days_since_last_purchase','Days since most recent qualifying order placed before cutoff and status known','Order status_updated_at < cutoff'),('late_deliveries_3m','Count prior-3m deliveries delivered before cutoff with days_late > 0','delivered_at < cutoff'),('avg_days_late_3m','Mean days late for deliveries observable before cutoff','delivered_at < cutoff'),('tickets_3m','Support tickets opened in prior 3m','opened_at < cutoff'),('unresolved_tickets_asof','Tickets opened before cutoff and not resolved before cutoff','opened_at < cutoff and (resolved_at null or >= cutoff)'),('avg_rating_history','Mean feedback rating submitted before cutoff','submitted_at < cutoff'),('sessions_1m','Unique deduplicated sessions in prior month','started_at < cutoff'),('product_views_1m','Product views in prior month','started_at < cutoff'),('add_to_cart_1m','Add-to-cart events in prior month','started_at < cutoff'),('outreach_3m','Outreach attempts in prior 3m','contacted_at < cutoff'),('category_breadth_6m','Distinct product categories in prior-6m qualifying orders','Order known delivered before cutoff; items/products lookup')]
pd.DataFrame(fd,columns=['feature','definition','availability/lookback']).to_csv(out/'feature_dictionary.csv',index=False)
print('CID',cid,'inventory\n',inv.to_string(index=False)); print('transitions\n',transition.to_string(index=False)); print('metrics',json.dumps(metrics,indent=2)); print('model summary',fit.summary())
