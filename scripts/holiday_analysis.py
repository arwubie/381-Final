"""Holiday comparisons against regular days pooled across July–September."""
from analysis import *


def holiday_analysis(s):
    regular = s[s.holiday.eq(0)]
    groups = {'Regular days (Jul–Sep)': regular,
              'Independence Day': s[s.date.eq('2023-07-04')],
              'Labor Day': s[s.date.eq('2023-09-04')],
              'Both holidays': s[s.holiday.eq(1)]}
    baseline = regular.any_purchase.mean()
    rows = []
    behaviors = []
    for label, d in groups.items():
        rate = d.any_purchase.mean()
        rows.append({'Period': label, 'Days': d.date.nunique(), 'Sessions': len(d),
                     'Purchase sessions': int(d.any_purchase.sum()),
                     'Purchase rate (%)': 100*rate,
                     'Purchases per 10,000 sessions': 10000*rate,
                     'Relative difference vs regular (%)': 100*(rate/baseline-1),
                     'Sessions per day': len(d)/d.date.nunique(),
                     'Purchase sessions per day': d.any_purchase.sum()/d.date.nunique()})
        behaviors.append({'Period': label,
                          'Early views per session': d.views.mean(),
                          'Sessions with early like (%)': 100*d.likes.gt(0).mean(),
                          'Sessions with early cart (%)': 100*d.carts.gt(0).mean(),
                          'Sessions with early checkout (%)': 100*d.checkouts.gt(0).mean(),
                          'Early active seconds': d.active_seconds.mean()})
    table = pd.DataFrame(rows)
    save_table(table, 'holiday_pooled_comparison')
    behavior = pd.DataFrame(behaviors)
    save_table(behavior, 'holiday_pooled_behavior')
    colors = ['#8a9aa5', '#307ca6', '#e07a45', '#7556a3']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    labels = ['Regular days\nJul–Sep', 'Independence\nDay', 'Labor\nDay', 'Both\nholidays']
    for ax, col, title, ylabel in [
        (axes[0], 'Purchases per 10,000 sessions', 'How likely was a session to include a purchase?', 'Purchase sessions per 10,000 sessions'),
        (axes[1], 'Purchase sessions per day', 'How many purchase sessions were recorded per day?', 'Average purchase sessions per observed day')]:
        bars = ax.bar(labels, table[col], color=colors)
        ax.bar_label(bars, labels=[f'{v:.1f}' for v in table[col]], padding=4)
        ax.set(title=title, ylabel=ylabel, ylim=(0, table[col].max()*1.25))
        ax.tick_params(axis='x', labelsize=9)
        ax.set_title(title, fontsize=10)
    save_plot('holiday_pooled_comparison')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, title in [
        (axes[0], 'Sessions with early cart (%)', 'Cart activity in the first five minutes'),
        (axes[1], 'Sessions with early checkout (%)', 'Checkout activity in the first five minutes')]:
        bars = ax.bar(labels, behavior[col], color=colors)
        ax.bar_label(bars, labels=[f'{v:.2f}%' for v in behavior[col]], padding=4)
        ax.set(ylabel='Share of sessions (%)', ylim=(0, behavior[col].max()*1.3))
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis='x', labelsize=9)
    save_plot('holiday_pooled_behavior')
    return table, behavior


def intuitive_factors(s):
    coef = pd.read_csv(OUT/'logistic_associations.csv').set_index('feature').coefficient
    sd = pd.read_csv(OUT/'numeric_scaling.csv').set_index('feature').training_sd
    contrasts = [
        ('One additional early checkout start', np.exp(coef.checkouts/sd.checkouts)),
        ('One additional early cart addition', np.exp(coef.carts/sd.carts)),
        ('60 more seconds of early activity', np.exp(coef.active_seconds*60/sd.active_seconds)),
        ('Mean viewed price increases from $10 to $20', np.exp(coef.log_mean_view_price*(np.log1p(20)-np.log1p(10))/sd.log_mean_view_price)),
        ('New rather than Good item condition', np.exp(coef['condition_New']-coef['condition_Good']))]
    factors = pd.DataFrame(contrasts, columns=['Change, holding other predictors fixed', 'Conditional odds ratio'])
    save_table(factors, 'interpretable_factors')
    eligible = s[~s.early_purchase].copy()
    eligible['early_checkout'] = np.where(eligible.checkouts.gt(0), 'Early checkout', 'No early checkout')
    t = rate_table(eligible, 'early_checkout')
    t['purchase_rate_percent'] = 100*t.purchase_rate
    save_table(t[['early_checkout', 'sessions', 'purchases', 'purchase_rate_percent']], 'checkout_purchase_rates')
    return factors, t


if __name__ == '__main__':
    s = pd.read_parquet(ROOT/'data/sessions.parquet')
    holiday_analysis(s)
    intuitive_factors(s)
