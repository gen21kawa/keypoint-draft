const dollars = new Intl.NumberFormat('en-US', {
  style: 'currency', currency: 'USD', minimumFractionDigits: 2, maximumFractionDigits: 8
});

function usd(amount) {
  const value = Number(amount);
  if (value > 0 && value < 0.00000001) return '<$0.00000001 USD';
  return dollars.format(value) + ' USD';
}

export function runCostText(run) {
  if (!run || run.usd == null) return 'Cost unavailable';
  const labels = {
    reported: 'provider-reported', estimated: 'estimated', cached: 'saved prediction',
    demo: 'offline demo', rejected: 'request rejected'
  };
  return `${usd(run.usd)} (${labels[run.kind]})`;
}

export function projectCostText(costs, pending = false) {
  const {total_usd, estimated_runs, unknown_runs, legacy_untracked} = costs;
  if (!unknown_runs && !legacy_untracked) {
    const label = estimated_runs ? 'Estimated project total' : 'Project total';
    return `${label} ${usd(total_usd)}`;
  }
  const parts = [];
  const unpriced = unknown_runs - Number(pending);
  if (Number(total_usd) === 0 && (unpriced || legacy_untracked)) {
    parts.push('Project cost unavailable');
  } else {
    const label = estimated_runs ? 'Estimated project subtotal' : 'Project subtotal';
    parts.push(`${label} ${usd(total_usd)}`);
  }
  if (unpriced) parts.push(`${unpriced} unpriced run${unpriced === 1 ? '' : 's'}`);
  if (pending) parts.push('1 run pending');
  if (legacy_untracked) parts.push('excludes runs before cost tracking');
  return parts.join(' · ');
}
