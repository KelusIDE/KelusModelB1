import { useState } from 'react';
import { UNIT_KEY, dayName, localDate, placeName, storedUnit, toUnit } from '../../site/weather.js';
import type { WeatherResult } from './engine';
import './weather.css';

const OUT = { target: '_blank', rel: 'noopener noreferrer' } as const;

const savedUnit = () => storedUnit() as 'C' | 'F';

// OpenWeather icon codes: 01 clear, 02 few clouds, 03 scattered, 04 broken, 09 showers, 10 rain, 11 thunder, 13 snow, 50 mist; d/n.
type Sky = 'clear' | 'clear-night' | 'clouds' | 'rain' | 'storm' | 'snow' | 'mist';
function sky(icon: string): Sky {
  const kind = icon.slice(0, 2), night = icon.endsWith('n');
  if (kind === '01' || kind === '02') return night ? 'clear-night' : 'clear';
  if (kind === '09' || kind === '10') return 'rain';
  if (kind === '11') return 'storm';
  if (kind === '13') return 'snow';
  if (kind === '50') return 'mist';
  return 'clouds';
}

function WeatherIcon({ icon, size = 28 }: { icon: string; size?: number }) {
  const kind = icon.slice(0, 2), night = icon.endsWith('n');
  const sun = <g className="wx-sun"><circle cx="12" cy="12" r="4.2" />{[0, 45, 90, 135, 180, 225, 270, 315].map(a => <line key={a} x1="12" y1="3.2" x2="12" y2="5.4" transform={`rotate(${a} 12 12)`} />)}</g>;
  const moon = <path className="wx-moon" d="M15.5 4.5a7.5 7.5 0 1 0 4 12.6A6.2 6.2 0 0 1 15.5 4.5Z" />;
  const cloud = (dx = 0, dy = 0, cls = 'wx-cloud') => <path className={cls} transform={`translate(${dx} ${dy})`} d="M7.5 18.5h9a3.8 3.8 0 0 0 .4-7.6 5.2 5.2 0 0 0-9.9 1.4 3.1 3.1 0 0 0 .5 6.2Z" />;
  const drops = (n: number) => <g className="wx-rain">{Array.from({ length: n }, (_, i) => <line key={i} x1={8.5 + i * 3.2} y1="20" x2={7.6 + i * 3.2} y2="22.6" />)}</g>;
  let art;
  if (kind === '01') art = night ? moon : sun;
  else if (kind === '02') art = <>{night ? <g transform="translate(-3 -3) scale(.8)">{moon}</g> : <g transform="translate(-3.5 -3.5) scale(.75)">{sun}</g>}{cloud(1.5, 1.5)}</>;
  else if (kind === '03') art = cloud(0, -1);
  else if (kind === '04') art = <>{cloud(-3, -3.5, 'wx-cloud wx-back')}{cloud(1, -0.5)}</>;
  else if (kind === '09') art = <>{cloud(0, -3)}{drops(3)}</>;
  else if (kind === '10') art = <>{night ? null : <g transform="translate(-4 -5) scale(.7)">{sun}</g>}{cloud(0, -3)}{drops(3)}</>;
  else if (kind === '11') art = <>{cloud(0, -3)}<path className="wx-bolt" d="m12.6 15.8-2.6 4h2.4l-1.4 3.4 3.8-4.8h-2.5l1.6-2.6Z" /></>;
  else if (kind === '13') art = <>{cloud(0, -3)}<g className="wx-snow">{[8.4, 12, 15.6].map(x => <circle key={x} cx={x} cy={21} r="0.95" />)}</g></>;
  else art = <g className="wx-mist">{[8, 12, 16, 20].map((y, i) => <line key={y} x1={3 + (i % 2) * 2} y1={y - 2} x2={21 - (i % 2) * 2} y2={y - 2} />)}</g>;
  return <svg className="wx-icon" width={size} height={size} viewBox="0 0 24 24" aria-hidden="true">{art}</svg>;
}

const clock = (seconds: number, offset: number, withMinutes = false) =>
  localDate(seconds, offset).toLocaleTimeString('en-US', { hour: 'numeric', ...(withMinutes && { minute: '2-digit' }), timeZone: 'UTC' });
const COMPASS = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];
const capital = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

export function WeatherReply({ result }: { result: WeatherResult }) {
  const [unit, setUnit] = useState<'C' | 'F'>(savedUnit);
  const choose = (next: 'C' | 'F') => { setUnit(next); try { localStorage.setItem(UNIT_KEY, next); } catch { /* private mode */ } };
  const { current, hours, place, offset } = result;
  const today = localDate(current.at, offset).toISOString().slice(0, 10);
  // Late at night today has only the current reading left: no range to show.
  const days = result.days.filter(d => !(d.date === today && d.min === d.max));
  const todayRow = days.find(d => d.date === today) || days[0];
  const t = (c: number) => `${toUnit(c, unit)}°`;
  const lows = Math.min(...days.map(d => d.min)), highs = Math.max(...days.map(d => d.max)), span = Math.max(1, highs - lows);
  const wind = unit === 'F' ? `${Math.round(current.wind * 2.237)} mph` : `${Math.round(current.wind * 3.6)} km/h`;
  const tomorrow = result.request.when === 'tomorrow' ? days.find(d => d.date > today) : null;
  return (
    <section className={`weather reply wx-${sky(current.icon)}`} aria-label={`Weather in ${placeName(place)}`}>
      <div className="wx-glow" aria-hidden="true" />
      <header className="wx-head">
        <div>
          <p className="wx-place"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 21s-6-5.6-6-11a6 6 0 0 1 12 0c0 5.4-6 11-6 11Z" /><circle cx="12" cy="10" r="2.2" /></svg>{placeName(place)}</p>
          <p className="wx-time">{localDate(current.at, offset).toLocaleDateString('en-US', { weekday: 'long', timeZone: 'UTC' })} · {clock(current.at, offset, true)} local time</p>
        </div>
        <div className="wx-units" role="group" aria-label="Temperature unit">
          {(['C', 'F'] as const).map(u => <button key={u} type="button" aria-pressed={unit === u} onClick={() => choose(u)}>°{u}</button>)}
        </div>
      </header>

      <div className="wx-now">
        <WeatherIcon icon={current.icon} size={84} />
        <div>
          <p className="wx-temp">{t(current.temp)}</p>
          <p className="wx-desc">{capital(current.description || current.main)}</p>
          {todayRow && todayRow.date === today && <p className="wx-range">H {t(todayRow.max)} · L {t(todayRow.min)}</p>}
        </div>
      </div>

      {tomorrow && <p className="wx-note"><strong>Tomorrow:</strong> {t(tomorrow.min)} to {t(tomorrow.max)}, {tomorrow.description || tomorrow.main.toLowerCase()}{tomorrow.pop >= 20 ? `, ${tomorrow.pop}% chance of rain` : ''}.</p>}

      <dl className="wx-stats">
        <div><dt>Feels like</dt><dd>{t(current.feels)}</dd></div>
        <div><dt>Humidity</dt><dd>{current.humidity}%</dd></div>
        <div><dt>Wind</dt><dd><svg className="wx-arrow" viewBox="0 0 24 24" style={{ transform: `rotate(${current.windDeg + 180}deg)` }} aria-hidden="true"><path d="M12 4v16m0-16-5 5m5-5 5 5" /></svg>{wind} {COMPASS[Math.round(current.windDeg / 45) % 8]}</dd></div>
        {current.sunrise && current.sunset && <div><dt>{current.at > current.sunrise && current.at < current.sunset ? 'Sunset' : 'Sunrise'}</dt>
          <dd>{clock(current.at > current.sunrise && current.at < current.sunset ? current.sunset : current.sunrise, offset, true)}</dd></div>}
      </dl>

      <ol className="wx-hours" aria-label="Next 24 hours" tabIndex={0}>
        {hours.map((hour, i) => (
          <li key={hour.at}>
            <span className="wx-hour">{i === 0 ? 'Soon' : clock(hour.at, offset)}</span>
            <WeatherIcon icon={hour.icon} size={30} />
            <strong>{t(hour.temp)}</strong>
            <span className="wx-pop">{hour.pop >= 20 ? `${hour.pop}%` : ''}</span>
          </li>
        ))}
      </ol>

      <ol className="wx-days" aria-label="Next days">
        {days.map(day => (
          <li key={day.date}>
            <span className="wx-day">{dayName(day.date, today)}</span>
            <WeatherIcon icon={day.icon} size={26} />
            <span className="wx-pop">{day.pop >= 20 ? `${day.pop}%` : ''}</span>
            <span className="wx-low">{t(day.min)}</span>
            <span className="wx-bar" aria-hidden="true"><i style={{ left: `${((day.min - lows) / span) * 100}%`, right: `${((highs - day.max) / span) * 100}%` }} /></span>
            <span className="wx-high">{t(day.max)}</span>
          </li>
        ))}
      </ol>
      <p className="wx-credit">Weather data from <a href="https://openweathermap.org/" {...OUT}>OpenWeather</a>{result.request.where ? '' : ' · your location was rounded to about 1 km'}</p>
    </section>
  );
}
