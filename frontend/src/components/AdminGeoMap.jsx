import React, { useEffect, useMemo, useRef, useState } from 'react'

const LEAFLET_CSS = 'https://unpkg.com/leaflet@1.9.4/dist/leaflet.css'
const LEAFLET_JS = 'https://unpkg.com/leaflet@1.9.4/dist/leaflet.js'
const HEAT_JS = 'https://unpkg.com/leaflet.heat@0.2.0/dist/leaflet-heat.js'

const DEFAULT_CENTER = [35.8256, 10.6084] // Sousse, Tunisia

// Lightweight Tunisian fallback lookup for complaints that mention a city/street without a GPS pin
const TUNISIA_GEO_HINTS = [
  ['kalaa sghira', [35.8235, 10.5582], 'Kalaa Sghira'],
  ['kalaa kebira', [35.8719, 10.5378], 'Kalaa Kebira'],
  ['habib bourguiba', [35.8288, 10.6406], 'Avenue Habib Bourguiba, Sousse'],
  ['beb el gharbi', [35.8238, 10.6345], 'Beb El Gharbi, Sousse'],
  ['bled arbi', [35.8254, 10.6386], 'Medina / Bled Arbi, Sousse'],
  ['sahloul', [35.8397, 10.5944], 'Sahloul, Sousse'],
  ['khezama', [35.8473, 10.6143], 'Khezama, Sousse'],
  ['soussa', [35.8256, 10.6084], 'Sousse'],
  ['sousse', [35.8256, 10.6084], 'Sousse'],
  ['monastir', [35.7643, 10.8113], 'Monastir'],
  ['gremda', [34.7725, 10.7429], 'Route de Gremda, Sfax'],
  ['قرمدة', [34.7725, 10.7429], 'Route de Gremda, Sfax'],
  ['sfax', [34.7406, 10.7603], 'Sfax'],
  ['صفاقس', [34.7406, 10.7603], 'Sfax'],
  ['marseille', [36.8003, 10.1811], 'Rue de Marseille, Tunis'],
  ['tunis', [36.8065, 10.1815], 'Tunis'],
  ['تونس', [36.8065, 10.1815], 'Tunis'],
  ['nabeul', [36.4513, 10.7357], 'Nabeul'],
  ['bizerte', [37.2746, 9.8739], 'Bizerte'],
  ['kairouan', [35.6781, 10.0963], 'Kairouan'],
  ['hammamet', [36.4000, 10.6167], 'Hammamet'],
  ['سوسة', [35.8256, 10.6084], 'Sousse'],
]

const CATEGORY_STYLE = {
  'Public lighting': { color: '#eab308', code: 'L' },
  'Roads & sidewalks': { color: '#64748b', code: 'R' },
  'Waste & sanitation': { color: '#16a34a', code: 'W' },
  'Water & plumbing': { color: '#0284c7', code: 'P' },
  Noise: { color: '#9333ea', code: 'N' },
  'Heating & housing': { color: '#ea580c', code: 'H' },
  'Parking & traffic': { color: '#2563eb', code: 'T' },
  'Parks & trees': { color: '#10b981', code: 'G' },
}

const PRIORITY_RING = {
  Critical: { border: '#dc2626', size: 34, weight: 1.0 },
  High: { border: '#ea580c', size: 30, weight: 0.78 },
  Medium: { border: '#d97706', size: 26, weight: 0.52 },
  Low: { border: '#10b981', size: 24, weight: 0.3 },
}

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const existing = document.querySelector(`script[src="${src}"]`)
    if (existing && existing.dataset.loaded === 'true') {
      resolve()
      return
    }
    if (existing) {
      existing.addEventListener('load', resolve)
      existing.addEventListener('error', reject)
      return
    }
    const script = document.createElement('script')
    script.src = src
    script.async = true
    script.onload = () => {
      script.dataset.loaded = 'true'
      resolve()
    }
    script.onerror = reject
    document.body.appendChild(script)
  })
}

async function ensureLeafletWithHeat() {
  if (!document.querySelector(`link[href="${LEAFLET_CSS}"]`)) {
    const link = document.createElement('link')
    link.rel = 'stylesheet'
    link.href = LEAFLET_CSS
    document.head.appendChild(link)
  }
  if (!window.L) {
    await loadScript(LEAFLET_JS)
  }
  if (!window.L?.heatLayer) {
    try {
      await loadScript(HEAT_JS)
    } catch {
      // Graceful fallback if heat plugin fails to load
    }
  }
  return window.L
}

function resolveCoords(c) {
  if (c.latitude != null && c.longitude != null) {
    return {
      lat: Number(c.latitude),
      lng: Number(c.longitude),
      approx: false,
      area: c.location || c.provided_location || 'Pinned location',
    }
  }
  const haystack = `${c.location || ''} ${c.provided_location || ''} ${c.input_text || ''}`.toLowerCase()
  for (const [key, coords, label] of TUNISIA_GEO_HINTS) {
    if (haystack.includes(key)) {
      // Tiny deterministic jitter so overlapping approximate points remain individually clickable
      const jLat = (((c.id || 1) * 37) % 11 - 5) * 0.0012
      const jLng = (((c.id || 1) * 53) % 11 - 5) * 0.0012
      return {
        lat: coords[0] + jLat,
        lng: coords[1] + jLng,
        approx: true,
        area: c.location || label,
      }
    }
  }
  return null
}

export default function AdminGeoMap({ complaints, onSelectComplaint }) {
  const mapElRef = useRef(null)
  const mapRef = useRef(null)
  const layerGroupRef = useRef(null)
  const heatLayerRef = useRef(null)

  const [filterArea, setFilterArea] = useState('')
  const [filterDept, setFilterDept] = useState('')
  const [filterPrio, setFilterPrio] = useState('')
  const [showHeatmap, setShowHeatmap] = useState(true)
  const [showMarkers, setShowMarkers] = useState(true)
  const [mapReady, setMapReady] = useState(false)

  const geoComplaints = useMemo(() => {
    return complaints
      .map((c) => {
        const geo = resolveCoords(c)
        return geo ? { ...c, _geo: geo } : null
      })
      .filter(Boolean)
  }, [complaints])

  const areas = useMemo(
    () => Array.from(new Set(geoComplaints.map((c) => c._geo.area).filter(Boolean))).sort(),
    [geoComplaints]
  )
  const departments = useMemo(
    () => Array.from(new Set(geoComplaints.map((c) => c.responsible_department).filter(Boolean))).sort(),
    [geoComplaints]
  )

  const filtered = useMemo(() => {
    return geoComplaints.filter((c) => {
      if (filterArea && c._geo.area !== filterArea) return false
      if (filterDept && c.responsible_department !== filterDept) return false
      if (filterPrio && c.priority_level !== filterPrio) return false
      return true
    })
  }, [geoComplaints, filterArea, filterDept, filterPrio])

  // Geographic hotspots (~2 km spatial grid clustering)
  const hotspots = useMemo(() => {
    const buckets = new Map()
    for (const c of filtered) {
      const key = `${(c._geo.lat * 50).toFixed(0)}_${(c._geo.lng * 50).toFixed(0)}`
      if (!buckets.has(key)) {
        buckets.set(key, {
          key,
          latSum: 0,
          lngSum: 0,
          count: 0,
          urgent: 0,
          area: c._geo.area,
          categories: {},
        })
      }
      const b = buckets.get(key)
      b.latSum += c._geo.lat
      b.lngSum += c._geo.lng
      b.count += 1
      if (c.priority_level === 'Critical' || c.priority_level === 'High') b.urgent += 1
      b.categories[c.complaint_category] = (b.categories[c.complaint_category] || 0) + 1
    }
    return Array.from(buckets.values())
      .map((b) => ({
        ...b,
        lat: b.latSum / b.count,
        lng: b.lngSum / b.count,
        topCat: Object.entries(b.categories).sort((a, z) => z[1] - a[1])[0]?.[0] || '',
      }))
      .sort((a, b) => b.count - a.count || b.urgent - a.urgent)
  }, [filtered])

  // Initialize Leaflet map once
  useEffect(() => {
    let active = true
    ensureLeafletWithHeat()
      .then((L) => {
        if (!active || !mapElRef.current || mapRef.current) return
        const map = L.map(mapElRef.current).setView(DEFAULT_CENTER, 12)
        L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
          attribution: '&copy; OpenStreetMap contributors',
          maxZoom: 19,
        }).addTo(map)
        layerGroupRef.current = L.layerGroup().addTo(map)
        mapRef.current = map
        setMapReady(true)
        setTimeout(() => map.invalidateSize(), 150)
      })
      .catch(() => {})

    return () => {
      active = false
      if (mapRef.current) {
        mapRef.current.remove()
        mapRef.current = null
        layerGroupRef.current = null
        heatLayerRef.current = null
      }
    }
  }, [])

  // Render markers, heatmap & hotspot rings whenever filters change
  useEffect(() => {
    if (!mapReady || !mapRef.current || !layerGroupRef.current || !window.L) return
    const L = window.L
    const map = mapRef.current
    const group = layerGroupRef.current
    group.clearLayers()

    if (heatLayerRef.current) {
      map.removeLayer(heatLayerRef.current)
      heatLayerRef.current = null
    }

    if (showHeatmap && filtered.length > 0) {
      const points = filtered.map((c) => {
        const w = PRIORITY_RING[c.priority_level]?.weight ?? 0.5
        return [c._geo.lat, c._geo.lng, w]
      })
      if (typeof L.heatLayer === 'function') {
        heatLayerRef.current = L.heatLayer(points, {
          radius: 34,
          blur: 24,
          maxZoom: 16,
          gradient: { 0.2: '#2563eb', 0.45: '#10b981', 0.7: '#f59e0b', 1.0: '#dc2626' },
        }).addTo(map)
      } else {
        // Fallback translucent circles if leaflet.heat CDN is blocked
        for (const [lat, lng, w] of points) {
          L.circle([lat, lng], {
            radius: 320 * w,
            color: 'transparent',
            fillColor: w >= 0.75 ? '#dc2626' : '#f59e0b',
            fillOpacity: 0.28,
          }).addTo(group)
        }
      }
    }

    // Draw dashed pulse ring for multi-report hotspots
    for (const h of hotspots) {
      if (h.count >= 2) {
        L.circle([h.lat, h.lng], {
          radius: Math.min(900, 260 + h.count * 90),
          color: h.urgent > 0 ? '#dc2626' : '#2563eb',
          weight: 2,
          dashArray: '6 5',
          fillColor: h.urgent > 0 ? '#dc2626' : '#2563eb',
          fillOpacity: 0.08,
        }).addTo(group)
      }
    }

    if (showMarkers) {
      for (const c of filtered) {
        const cat = CATEGORY_STYLE[c.complaint_category] || { color: '#475569', code: '?' }
        const prio = PRIORITY_RING[c.priority_level] || PRIORITY_RING.Medium
        const icon = L.divIcon({
          className: 'geo-marker-wrap',
          html: `<div class="geo-marker ${c.priority_level === 'Critical' ? 'pulse' : ''}" style="width:${prio.size}px;height:${prio.size}px;background:${cat.color};border-color:${prio.border};">${cat.code}</div>`,
          iconSize: [prio.size, prio.size],
          iconAnchor: [prio.size / 2, prio.size / 2],
        })
        const marker = L.marker([c._geo.lat, c._geo.lng], { icon })
        marker.bindTooltip(
          `<strong>#${c.id} · ${c.complaint_category}</strong><br/>${c.priority_level} · ${c._geo.area}${c._geo.approx ? ' <em>(approx.)</em>' : ''}`,
          { direction: 'top' }
        )
        marker.on('click', () => onSelectComplaint(c))
        marker.addTo(group)
      }
    }

    if (filtered.length > 0) {
      const bounds = L.latLngBounds(filtered.map((c) => [c._geo.lat, c._geo.lng]))
      map.fitBounds(bounds.pad(0.28), { maxZoom: 14 })
    }
  }, [mapReady, filtered, hotspots, showHeatmap, showMarkers])

  const focusHotspot = (h) => {
    if (mapRef.current) {
      mapRef.current.flyTo([h.lat, h.lng], 14, { duration: 0.7 })
    }
  }

  return (
    <div className="geo-layout fade-up">
      <div className="card" style={{ marginBottom: 0 }}>
        <div className="card-header">
          <div>
            <h2>Geographic Intelligence &amp; Hotspot Map</h2>
            <p className="muted" style={{ margin: '3px 0 0' }}>
              Showing <strong>{filtered.length}</strong> mapped complaint(s) out of {complaints.length} total
              {complaints.length - geoComplaints.length > 0 && ` (${complaints.length - geoComplaints.length} without location)`}
            </p>
          </div>
          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
            <label className="toggle-pill">
              <input type="checkbox" checked={showMarkers} onChange={(e) => setShowMarkers(e.target.checked)} />
              Markers
            </label>
            <label className="toggle-pill">
              <input type="checkbox" checked={showHeatmap} onChange={(e) => setShowHeatmap(e.target.checked)} />
              Heatmap
            </label>
          </div>
        </div>

        <div className="geo-filters">
          <select value={filterArea} onChange={(e) => setFilterArea(e.target.value)}>
            <option value="">All neighborhoods / locations</option>
            {areas.map((a) => <option key={a} value={a}>{a}</option>)}
          </select>
          <select value={filterDept} onChange={(e) => setFilterDept(e.target.value)}>
            <option value="">All departments</option>
            {departments.map((d) => <option key={d} value={d}>{d}</option>)}
          </select>
          <select value={filterPrio} onChange={(e) => setFilterPrio(e.target.value)}>
            <option value="">All priorities</option>
            <option value="Critical">Critical</option>
            <option value="High">High</option>
            <option value="Medium">Medium</option>
            <option value="Low">Low</option>
          </select>
        </div>

        <div ref={mapElRef} className="admin-geo-map" />

        <div className="geo-legend">
          {Object.entries(CATEGORY_STYLE).map(([cat, st]) => (
            <span key={cat} className="legend-item">
              <i style={{ background: st.color }}>{st.code}</i>
              {cat}
            </span>
          ))}
        </div>
      </div>

      <aside className="card" style={{ marginBottom: 0 }}>
        <div className="card-header">
          <h2>Geographic Hotspots</h2>
          <span className="nav-count alert">{hotspots.filter((h) => h.count >= 2).length}</span>
        </div>
        {hotspots.length === 0 ? (
          <p className="muted">No mappable complaints match the selected filters.</p>
        ) : (
          <div className="hotspot-list">
            {hotspots.map((h) => (
              <button
                type="button"
                key={h.key}
                className={`hotspot-item ${h.count >= 2 ? 'active-spot' : ''}`}
                onClick={() => focusHotspot(h)}
              >
                <div className="hotspot-top">
                  <strong>{h.area}</strong>
                  <span className={`badge ${h.urgent > 0 ? 'High' : 'Low'}`}>{h.count} report{h.count > 1 ? 's' : ''}</span>
                </div>
                <div className="muted" style={{ fontSize: '0.76rem' }}>
                  Top: {h.topCat} · {h.urgent} urgent
                </div>
              </button>
            ))}
          </div>
        )}
      </aside>
    </div>
  )
}
