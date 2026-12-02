import { useEffect, useState } from 'react'
import { api } from './api'
import { RefreshCw, TrendingUp, TrendingDown, Activity } from 'lucide-react'

const inr = n => Number(n).toLocaleString('en-IN', { style: 'currency', currency: 'INR', maximumFractionDigits: 2 })
export default function App() {
  const [rows, setRows] = useState([])
  const [health, setHealth] = useState('checking')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const load = async () => {
    setLoading(true); setError('')
    try {
      const [p, h] = await Promise.all([api.get('/api/predictions?limit=50'), api.get('/health')])
      setRows(p.data); setHealth(h.data.database)
    } catch (e) {
      setError(e.response?.data?.detail || 'Cannot reach API. Start FastAPI and check its database connection.')
      setHealth('offline')
    } finally { setLoading(false) }
  }
  const runPipeline = async () => {
    try { await api.post('/api/run-pipeline'); alert('Pipeline started. Watch the backend terminal, then refresh.'); }
    catch { alert('Could not start pipeline. Check backend logs.'); }
  }
  useEffect(() => { load() }, [])
  const best = rows[0]
  return <main className="shell">
    <header className="top">
      <div><p className="eyebrow">NSE · QUANT RESEARCH</p><h1>AI Stock Predictor</h1>
        <p className="sub">Next-trading-session close estimate · Nifty 50 · ML ensemble</p></div>
      <div className="actions"><span className={`status ${health}`}>● Database {health}</span>
        <button onClick={load} disabled={loading}><RefreshCw size={16}/> Refresh</button>
        <button className="primary" onClick={runPipeline}>Run pipeline</button></div>
    </header>
    {error && <div className="error">{error}</div>}
    <section className="stats">
      <article><span>Stocks forecast</span><strong>{rows.length} / 50</strong><small>Latest available batch</small></article>
      <article><span>Top ranked symbol</span><strong>{best?.symbol || '—'}</strong><small>{best ? `${best.predicted_return_pct.toFixed(2)}% model estimate` : 'Run training first'}</small></article>
      <article><span>Forecast horizon</span><strong>1 session</strong><small>Next available trading day</small></article>
    </section>
    <section className="panel">
      <div className="panel-head"><div><h2>Top 5 model estimates</h2><p>Ranked by estimated percentage change, not confidence.</p></div>
        <Activity size={22}/></div>
      {loading ? <p className="empty">Loading forecasts…</p> : rows.length === 0 ? <p className="empty">No predictions yet. Start the backend, configure MySQL, then run <code>python -m app.pipeline --period 5y</code>.</p> :
      <div className="table-wrap"><table><thead><tr><th>Rank</th><th>Symbol</th><th>Last close</th><th>Estimated close</th><th>Estimated change</th><th>Holdout MAE</th><th>As of</th></tr></thead>
      <tbody>{rows.slice(0,5).map((r,i) => <tr key={r.ticker}><td>#{i+1}</td><td className="symbol">{r.symbol}</td><td>{inr(r.last_close)}</td><td>{inr(r.predicted_close)}</td>
        <td className={r.predicted_return_pct >= 0 ? 'positive' : 'negative'}>{r.predicted_return_pct >= 0 ? <TrendingUp size={15}/> : <TrendingDown size={15}/>} {r.predicted_return_pct.toFixed(2)}%</td>
        <td>{inr(r.holdout_mae)}</td><td>{r.as_of_date}</td></tr>)}</tbody></table></div>}
    </section>
    <section className="panel"><h2>All available forecasts</h2>
      {rows.length > 5 && <div className="table-wrap"><table><thead><tr><th>Symbol</th><th>Last close</th><th>Forecast</th><th>Change</th></tr></thead><tbody>
        {rows.slice(5).map(r=><tr key={r.ticker}><td className="symbol">{r.symbol}</td><td>{inr(r.last_close)}</td><td>{inr(r.predicted_close)}</td><td className={r.predicted_return_pct>=0?'positive':'negative'}>{r.predicted_return_pct.toFixed(2)}%</td></tr>)}
      </tbody></table></div>}
    </section>
    <footer>For education and research only. Forecasts are uncertain and are not investment advice. Historical backtest error does not guarantee future performance.</footer>
  </main>
}
