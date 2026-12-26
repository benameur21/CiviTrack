import React, { useEffect, useRef, useState } from 'react'

const LEAFLET_CSS = 'https://unpkg.com/leaflet@1.9.4/dist/leaflet.css'
const LEAFLET_JS = 'https://unpkg.com/leaflet@1.9.4/dist/leaflet.js'

// Default center: Sousse, Tunisia
const DEFAULT_CENTER = [35.8256, 10.6084]

function loadLeaflet() {
  return new Promise((resolve, reject) => {
    if (window.L) {
      resolve(window.L)
      return
    }
    if (!document.querySelector(`link[href="${LEAFLET_CSS}"]`)) {
      const link = document.createElement('link')
      link.rel = 'stylesheet'
      link.href = LEAFLET_CSS
      document.head.appendChild(link)
    }
    const existing = document.querySelector(`script[src="${LEAFLET_JS}"]`)
    if (existing) {
      existing.addEventListener('load', () => resolve(window.L))
      existing.addEventListener('error', reject)
      return
    }
    const script = document.createElement('script')
    script.src = LEAFLET_JS
    script.async = true
    script.onload = () => resolve(window.L)
    script.onerror = reject
    document.body.appendChild(script)
  })
}

export default function LocationMapPicker({ latitude, longitude, onChange }) {
  const containerRef = useRef(null)
  const mapRef = useRef(null)
  const markerRef = useRef(null)
  const [mapError, setMapError] = useState(false)

  useEffect(() => {
    let active = true
    loadLeaflet()
      .then((L) => {
        if (!active || !containerRef.current || mapRef.current) return
        const initLatLng = latitude != null && longitude != null ? [latitude, longitude] : DEFAULT_CENTER
        const map = L.map(containerRef.current).setView(initLatLng, 13)
        L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
          attribution: '&copy; OpenStreetMap',
          maxZoom: 19,
        }).addTo(map)

        if (latitude != null && longitude != null) {
          markerRef.current = L.marker([latitude, longitude]).addTo(map)
        }

        map.on('click', (e) => {
          const lat = Number(e.latlng.lat.toFixed(6))
          const lng = Number(e.latlng.lng.toFixed(6))
          if (markerRef.current) {
            markerRef.current.setLatLng([lat, lng])
          } else {
            markerRef.current = L.marker([lat, lng]).addTo(map)
          }
          onChange(lat, lng)
        })

        mapRef.current = map
      })
      .catch(() => {
        if (active) setMapError(true)
      })

    return () => {
      active = false
      if (mapRef.current) {
        mapRef.current.remove()
        mapRef.current = null
        markerRef.current = null
      }
    }
  }, [])

  // Sync external clear
  useEffect(() => {
    if (latitude == null && longitude == null && markerRef.current && mapRef.current) {
      mapRef.current.removeLayer(markerRef.current)
      markerRef.current = null
    }
  }, [latitude, longitude])

  if (mapError) {
    return (
      <div className="muted" style={{ padding: '10px 12px', border: '1px dashed var(--border)', borderRadius: 10 }}>
        Interactive map unavailable offline — enter address above or coordinates manually.
      </div>
    )
  }

  return (
    <div className="map-picker-wrap">
      <div ref={containerRef} className="map-picker" />
      <div className="map-picker-bar">
        <span>
          {latitude != null && longitude != null
            ? `Pin: ${latitude.toFixed(5)}, ${longitude.toFixed(5)}`
            : 'Click on the map to drop a location pin (Tunisia)'}
        </span>
        {latitude != null && longitude != null && (
          <button type="button" className="link-btn" onClick={() => onChange(null, null)}>
            Clear pin
          </button>
        )}
      </div>
    </div>
  )
}
