// Leaflet map with dark/satellite basemaps and a single editable AOI (rectangle or polygon).
/* global L */

const AOI_STYLE = { color: "#8ab4f8", weight: 2, fillOpacity: 0.12 };
const OVERLAY_STYLE = { color: "#ffcc00", weight: 2, dashArray: "4 4", fillOpacity: 0.05 };
const VIEW_KEY = "pixel-patrol:view";

/** Geodesic area of a GeoJSON Polygon/MultiPolygon/Feature(Collection) in km². */
export function areaKm2(geojson) {
  let total = 0;
  L.geoJSON(geojson).eachLayer((layer) => {
    const rings = layer.getLatLngs();
    // Polygon: [outer, ...holes]; MultiPolygon: [[outer, ...holes], ...]
    const polys = Array.isArray(rings[0][0]) ? rings : [rings];
    for (const [outer, ...holes] of polys) {
      total += L.GeometryUtil.geodesicArea(outer);
      for (const h of holes) total -= L.GeometryUtil.geodesicArea(h);
    }
  });
  return total / 1e6;
}

export function initMap(el, { onAoiChange }) {
  const saved = JSON.parse(localStorage.getItem(VIEW_KEY) || "null");
  const map = L.map(el, { zoomControl: true, worldCopyJump: true })
    .setView(saved ? saved.center : [54.68, 25.28], saved ? saved.zoom : 5);

  // All basemaps are keyless. Esri Dark Gray only goes to z16 natively; Leaflet upscales beyond.
  const esri = (path, opts = {}) => L.tileLayer(
    `https://server.arcgisonline.com/ArcGIS/rest/services/${path}/MapServer/tile/{z}/{y}/{x}`,
    { maxZoom: 19, ...opts });
  const dark = L.layerGroup([
    esri("Canvas/World_Dark_Gray_Base", { maxNativeZoom: 16, attribution: "&copy; Esri, HERE, Garmin, OSM" }),
    esri("Canvas/World_Dark_Gray_Reference", { maxNativeZoom: 16, pane: "shadowPane" }),
  ]).addTo(map);
  const streets = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19, className: "tiles-inverted",
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
  });
  const satellite = esri("World_Imagery", { attribution: "Imagery &copy; Esri, Maxar, Earthstar Geographics" });
  const labels = esri("Reference/World_Boundaries_and_Places", { pane: "shadowPane" });
  L.control.layers({ "Dark": dark, "Dark streets": streets, "Satellite": satellite },
    { "Labels (satellite)": labels }, { position: "topright" }).addTo(map);
  L.control.scale({ imperial: false }).addTo(map);

  map.on("moveend", () => {
    const c = map.getCenter();
    localStorage.setItem(VIEW_KEY, JSON.stringify({ center: [c.lat, c.lng], zoom: map.getZoom() }));
  });

  const aoiLayer = L.featureGroup().addTo(map);
  const overlayLayer = L.featureGroup().addTo(map);
  let drawer = null;

  const emit = () => onAoiChange(getAoi());

  function getAoi() {
    const layers = aoiLayer.getLayers();
    if (!layers.length) return null;
    const gj = aoiLayer.toGeoJSON();
    return gj.features.length === 1 ? gj.features[0] : gj;
  }

  function addEditable(layer) {
    aoiLayer.clearLayers();
    layer.setStyle?.(AOI_STYLE);
    aoiLayer.addLayer(layer);
    if (layer.editing) layer.editing.enable();
    emit();
  }

  function stopDrawing() {
    if (drawer) drawer.disable();
    drawer = null;
  }

  function start(kind) {
    stopDrawing();
    // showArea is off: leaflet-draw 1.0.4 throws on rectangles with it on; we show area ourselves.
    const opts = { shapeOptions: AOI_STYLE, showArea: false, allowIntersection: false };
    drawer = kind === "rectangle" ? new L.Draw.Rectangle(map, opts) : new L.Draw.Polygon(map, opts);
    drawer.enable();
  }

  map.on(L.Draw.Event.CREATED, (e) => { drawer = null; addEditable(e.layer); });
  map.on("draw:editvertex draw:editresize draw:editmove", emit);

  return {
    map,
    startRectangle: () => start("rectangle"),
    startPolygon: () => start("polygon"),
    stopDrawing,
    getAoi,
    /** Replace the AOI with GeoJSON (Feature, FeatureCollection, Polygon, MultiPolygon). */
    setAoi(geojson, { fit = true } = {}) {
      stopDrawing();
      const group = L.geoJSON(geojson, { style: AOI_STYLE });
      const layers = group.getLayers();
      if (!layers.length) throw new Error("GeoJSON contains no polygons");
      if (layers.some((l) => !(l instanceof L.Polygon))) throw new Error("Only polygons are supported");
      if (layers.length === 1) {
        // Re-create as a plain polygon so it can be edited.
        addEditable(L.polygon(layers[0].getLatLngs(), AOI_STYLE));
      } else {
        aoiLayer.clearLayers();
        layers.forEach((l) => aoiLayer.addLayer(l));
        emit();
      }
      if (fit) map.fitBounds(aoiLayer.getBounds(), { padding: [40, 40], maxZoom: 15 });
    },
    clear() { stopDrawing(); aoiLayer.clearLayers(); emit(); },
    /** Show a non-editable outline (e.g. the AOI of a past run). */
    showOverlay(geojson) {
      overlayLayer.clearLayers();
      if (!geojson) return;
      L.geoJSON(geojson, { style: OVERLAY_STYLE }).addTo(overlayLayer);
      map.fitBounds(overlayLayer.getBounds(), { padding: [40, 40], maxZoom: 15 });
    },
    goto(lat, lon, zoom = 12) { map.setView([lat, lon], zoom); },
  };
}
