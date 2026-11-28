// Three.js renderer for the bar grid: residual stream, embedding table and vocabulary rows.
// x = position, z = channel, height = value (sky positive / rose negative), amber arcs = attention.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DObject, CSS2DRenderer } from 'three/addons/renderers/CSS2DRenderer.js';
import type { SceneSpec } from './types';

const SKY = new THREE.Color('#78c3d7'); // stream / positive (deck rule hue)
const ROSE = new THREE.Color('#ec807f'); // negative
const AMBER = new THREE.Color('#f5a742'); // attention (deck --attn)
const SX_BASE = 1.15; // spacing along positions (widens for deep grids so labels do not collide)
const SZ_BASE = 0.9; // spacing along channels (shrinks for wide layers such as the 32-unit FFN hidden)

export interface HoverInfo {
  x: number; // px, relative to the host element
  y: number;
  label: string;
  channel: string | null;
  value: string;
}

interface Bar {
  mesh: THREE.Mesh<THREE.BoxGeometry, THREE.MeshStandardMaterial>;
  from: number;
  to: number;
}

export class GridScene {
  private renderer: THREE.WebGLRenderer;
  private labelRenderer: CSS2DRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(45, 1, 0.1, 500);
  private controls: OrbitControls;
  private root = new THREE.Group();
  private barGroup = new THREE.Group();
  private arcGroup = new THREE.Group();
  private labelGroup = new THREE.Group();
  private floor: THREE.Mesh;
  private grid: THREE.GridHelper | null = null;
  private geo = new THREE.BoxGeometry(1, 1, 1);
  private bars: Bar[] = [];
  private layout = '';
  private labelsKey = '';
  private nPos = 0;
  private nCh = 0;
  private sz = SZ_BASE;
  private sx = SX_BASE;
  private labelEls: HTMLDivElement[] = [];
  private t = 1; // tween progress 0..1
  private raf = 0;
  private clock = new THREE.Clock();
  private resizeObs: ResizeObserver;
  private reduceMotion = false;
  private spec: SceneSpec | null = null;
  private raycaster = new THREE.Raycaster();
  private pointer = new THREE.Vector2();
  private hovered: THREE.Mesh | null = null;
  /** Called with the bar under the pointer, or null. */
  onHover: ((info: HoverInfo | null) => void) | null = null;

  constructor(private host: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0x000000, 0);
    host.appendChild(this.renderer.domElement);

    this.labelRenderer = new CSS2DRenderer();
    const ld = this.labelRenderer.domElement;
    ld.style.position = 'absolute';
    ld.style.inset = '0';
    ld.style.pointerEvents = 'none';
    host.appendChild(ld);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.minDistance = 3;
    this.controls.maxDistance = 80;

    this.scene.add(new THREE.AmbientLight(0xffffff, 0.55));
    const key = new THREE.DirectionalLight(0xffffff, 1.4);
    key.position.set(6, 14, 10);
    this.scene.add(key);
    const rim = new THREE.DirectionalLight(0x4fd6b0, 0.45);
    rim.position.set(-8, 4, -10);
    this.scene.add(rim);

    this.floor = new THREE.Mesh(
      new THREE.PlaneGeometry(1, 1),
      new THREE.MeshBasicMaterial({ color: 0x0c2130, transparent: true, opacity: 0.55, side: THREE.DoubleSide, depthWrite: false }),
    );
    this.floor.rotation.x = -Math.PI / 2;
    this.root.add(this.floor, this.barGroup, this.arcGroup, this.labelGroup);
    this.scene.add(this.root);

    try {
      this.reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    } catch {
      this.reduceMotion = false;
    }

    const el = this.renderer.domElement;
    el.addEventListener('pointermove', this.handlePointer);
    el.addEventListener('pointerleave', this.handleLeave);

    this.resizeObs = new ResizeObserver(() => this.resize());
    this.resizeObs.observe(host);
    this.resize();
    this.loop();
  }

  update(spec: SceneSpec): void {
    this.spec = spec;
    this.setHovered(null);
    const nPos = spec.rows.length;
    const nCh = spec.rows[0]?.length ?? 0;
    const relayout = spec.layout !== this.layout || nPos !== this.nPos || nCh !== this.nCh;
    if (relayout) {
      this.rebuild(nPos, nCh);
      this.layout = spec.layout;
      this.fitCamera();
    }
    const glow = spec.glow && spec.glow.length ? new Set(spec.glow) : null;

    // Capture current animated heights so a new stage tweens from where we are.
    for (let p = 0; p < nPos; p++) {
      for (let c = 0; c < nCh; c++) {
        const bar = this.bars[p * nCh + c];
        const current = this.currentHeight(bar);
        bar.from = relayout ? 0 : current;
        bar.to = spec.rows[p][c] * spec.scale;
        const m = bar.mesh.material;
        const lit = !glow || glow.has(p);
        // Opaque when lit (avoids transparency-sorting stripes), translucent only when dimmed.
        if (m.transparent === lit) {
          m.transparent = !lit;
          m.depthWrite = lit;
          m.needsUpdate = true;
        }
        m.opacity = lit ? 1 : 0.18;
        m.emissiveIntensity = glow && lit ? 0.7 : 0.1;
        bar.mesh.userData.glow = !!(glow && lit);
      }
    }
    this.t = this.reduceMotion ? 1 : 0;

    const key = spec.layout + '|' + this.narrow() + '|' + spec.labels.join('|');
    if (key !== this.labelsKey) {
      this.buildLabels(spec.labels);
      this.labelsKey = key;
    }
    this.labelEls.forEach((el, p) => {
      el.classList.toggle('is-glow', !!glow && glow.has(p));
      el.classList.toggle('is-dim', !!glow && !glow.has(p));
    });
    this.buildGlowPlates(glow);
    this.buildArcs(spec);
  }

  /** Put the camera back where the layout started. */
  resetView(): void {
    if (this.layout) this.fitCamera();
  }

  private handlePointer = (e: PointerEvent): void => {
    if (e.buttons) return this.setHovered(null); // dragging the camera
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hit = this.raycaster.intersectObjects(this.barGroup.children, false)[0];
    const mesh = (hit?.object as THREE.Mesh | undefined) ?? null;
    this.setHovered(mesh);
    if (!mesh || !this.spec || !this.onHover) {
      this.onHover?.(null);
      return;
    }
    const idx = this.barGroup.children.indexOf(mesh);
    const p = Math.floor(idx / this.nCh);
    const c = idx % this.nCh;
    const v = this.spec.rows[p]?.[c];
    if (v === undefined) return this.onHover(null);
    const pct = this.spec.percent ?? (this.spec.positiveOnly && Math.max(...this.spec.rows.flat()) <= 1);
    this.onHover({
      x: e.clientX - rect.left,
      y: e.clientY - rect.top,
      label: this.spec.labels[p] ?? `#${p}`,
      channel: this.nCh > 1 ? (this.spec.channelLabels?.[c] ?? `c${c}`) : null,
      value: pct ? `${(v * 100).toFixed(v < 0.001 ? 4 : 1)}%` : v.toFixed(Math.abs(v) >= 100 ? 1 : 3),
    });
  };

  private handleLeave = (): void => {
    this.setHovered(null);
    this.onHover?.(null);
  };

  private setHovered(mesh: THREE.Mesh | null): void {
    if (this.hovered === mesh) return;
    if (this.hovered) this.hovered.userData.hover = false;
    this.hovered = mesh;
    if (mesh) mesh.userData.hover = true;
  }

  dispose(): void {
    cancelAnimationFrame(this.raf);
    this.renderer.domElement.removeEventListener('pointermove', this.handlePointer);
    this.renderer.domElement.removeEventListener('pointerleave', this.handleLeave);
    this.resizeObs.disconnect();
    this.controls.dispose();
    this.clearGroup(this.barGroup);
    this.clearGroup(this.arcGroup);
    this.clearLabels();
    this.geo.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
    this.labelRenderer.domElement.remove();
  }

  // ---------- internals ----------

  private xOf(p: number): number {
    return (p - (this.nPos - 1) / 2) * this.sx;
  }

  private zOf(c: number): number {
    return (c - (this.nCh - 1) / 2) * this.sz;
  }

  private rebuild(nPos: number, nCh: number): void {
    this.clearGroup(this.barGroup);
    this.bars = [];
    this.nPos = nPos;
    this.nCh = nCh;
    this.sz = nCh <= 8 ? SZ_BASE : Math.max(0.3, 7.2 / nCh);
    // Keep the footprint roughly square: few positions over many channels get wider spacing.
    this.sx = Math.max(SX_BASE, Math.min(3, (nCh * this.sz * 0.75) / Math.max(1, nPos)));
    const footX = Math.min(0.72 * this.sx, 1.2);
    const footZ = nCh === 1 ? 0.72 : this.sz * 0.7;
    for (let p = 0; p < nPos; p++) {
      for (let c = 0; c < nCh; c++) {
        const mat = new THREE.MeshStandardMaterial({
          color: SKY,
          emissive: SKY,
          emissiveIntensity: 0.1,
          roughness: 0.45,
          metalness: 0.1,
          transparent: false,
          opacity: 1,
        });
        const mesh = new THREE.Mesh(this.geo, mat);
        mesh.scale.set(footX, 0.001, footZ);
        mesh.position.set(this.xOf(p), 0, this.zOf(c));
        this.barGroup.add(mesh);
        this.bars.push({ mesh, from: 0, to: 0 });
      }
    }
    const w = nPos * this.sx + 1;
    const d = nCh * this.sz + 1;
    this.floor.scale.set(w, d, 1);
    if (this.grid) {
      this.root.remove(this.grid);
      this.grid.geometry.dispose();
      (this.grid.material as THREE.Material).dispose();
    }
    const size = Math.max(w, d);
    this.grid = new THREE.GridHelper(size, Math.round(size / this.sx), 0x24505f, 0x123042);
    this.grid.position.y = 0.002;
    (this.grid.material as THREE.Material).transparent = true;
    (this.grid.material as THREE.Material).opacity = 0.35;
    this.root.add(this.grid);
  }

  private currentHeight(bar: Bar | undefined): number {
    if (!bar) return 0;
    const e = easeInOut(this.t);
    return bar.from + (bar.to - bar.from) * e;
  }

  private buildLabels(labels: string[]): void {
    this.clearLabels();
    const front = this.zOf(this.nCh - 1) + 0.9;
    // Many columns (vocabulary rows): keep text horizontal and stagger every other label
    // onto a second line, so each label gets two columns of room instead of being rotated.
    const dense = this.nPos > 10 || (this.narrow() && this.nPos > 3);
    labels.forEach((text, p) => {
      const el = document.createElement('div');
      el.className = 'scene-label' + (dense ? (p % 2 ? ' scene-label-low' : ' scene-label-high') : '');
      el.textContent = text;
      el.title = text;
      const obj = new CSS2DObject(el);
      obj.position.set(this.xOf(p), 0, front);
      this.labelGroup.add(obj);
      this.labelEls.push(el);
    });
  }

  private clearLabels(): void {
    for (const child of [...this.labelGroup.children]) {
      if (child instanceof CSS2DObject) child.element.remove();
      this.labelGroup.remove(child);
    }
    this.labelEls = [];
  }

  private buildGlowPlates(glow: Set<number> | null): void {
    for (const child of [...this.root.children]) {
      if (child.userData.plate) {
        this.root.remove(child);
        (child as THREE.Mesh).geometry.dispose();
        ((child as THREE.Mesh).material as THREE.Material).dispose();
      }
    }
    if (!glow) return;
    for (const p of glow) {
      if (p < 0 || p >= this.nPos) continue;
      const plate = new THREE.Mesh(
        new THREE.PlaneGeometry(this.sx * 0.95, this.nCh * this.sz + 0.4),
        new THREE.MeshBasicMaterial({ color: AMBER, transparent: true, opacity: 0.22, side: THREE.DoubleSide, depthWrite: false }),
      );
      plate.rotation.x = -Math.PI / 2;
      plate.position.set(this.xOf(p), 0.01, 0);
      plate.userData.plate = true;
      this.root.add(plate);
    }
  }

  private buildArcs(spec: SceneSpec): void {
    this.clearGroup(this.arcGroup);
    if (!spec.arcs) return;
    let maxH = 0;
    for (const row of spec.rows) for (const v of row) maxH = Math.max(maxH, v * spec.scale);
    const base = Math.max(1.2, maxH + 0.5);
    const z = this.zOf(0) - 0.7; // behind the grid, so arcs do not hide the bars
    spec.arcs.forEach((row, i) => {
      row.forEach((wgt, j) => {
        if (j > i || wgt < 0.02) return;
        const mat = new THREE.MeshBasicMaterial({ color: AMBER, transparent: true, opacity: Math.min(1, wgt), depthWrite: false });
        if (i === j) {
          const ring = new THREE.Mesh(new THREE.TorusGeometry(0.28, 0.035 + 0.05 * wgt, 8, 24), mat);
          ring.position.set(this.xOf(i), base, z);
          this.arcGroup.add(ring);
          return;
        }
        const a = new THREE.Vector3(this.xOf(j), base, z);
        const b = new THREE.Vector3(this.xOf(i), base, z);
        const mid = a.clone().lerp(b, 0.5);
        mid.y += 0.5 + 0.45 * (i - j);
        const curve = new THREE.QuadraticBezierCurve3(a, mid, b);
        const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, 32, 0.025 + 0.06 * wgt, 6, false), mat);
        this.arcGroup.add(tube);
      });
      // Column marker so arcs visibly land on their token.
      const stem = new THREE.Mesh(
        new THREE.CylinderGeometry(0.02, 0.02, base, 6),
        new THREE.MeshBasicMaterial({ color: AMBER, transparent: true, opacity: 0.18 }),
      );
      stem.position.set(this.xOf(i), base / 2, z);
      this.arcGroup.add(stem);
    });
  }

  private clearGroup(g: THREE.Group): void {
    for (const child of [...g.children]) {
      g.remove(child);
      const mesh = child as THREE.Mesh;
      if (mesh.geometry && mesh.geometry !== this.geo) mesh.geometry.dispose();
      const m = mesh.material as THREE.Material | undefined;
      m?.dispose();
    }
  }

  private fitCamera(): void {
    // Distance so the whole grid fits both horizontally and vertically for the current aspect.
    const halfW = (this.nPos * this.sx) / 2 + 0.8;
    const halfD = (this.nCh * this.sz) / 2 + 0.8;
    const flat = this.nCh === 1;
    const vHalf = THREE.MathUtils.degToRad(this.camera.fov / 2);
    const hHalf = Math.atan(Math.tan(vHalf) * (this.camera.aspect || 1.6));
    const needW = halfW / Math.tan(hHalf);
    const needH = (flat ? 3.2 : Math.max(halfD, 3)) / Math.tan(vHalf);
    const dist = Math.max(needW, needH, 6) * (flat ? 1.0 : 1.08) + (flat ? 0 : halfD);
    const dir = flat ? new THREE.Vector3(0.05, 0.32, 1) : new THREE.Vector3(0.12, 0.62, 1);
    dir.normalize().multiplyScalar(dist);
    this.controls.target.set(0, flat ? 1.0 : 0.6, 0);
    this.camera.position.copy(this.controls.target).add(dir);
    this.controls.update();
  }

  /** Narrow viewports (phones) need staggered labels even for a handful of columns. */
  private narrow(): boolean {
    return this.host.clientWidth < 560;
  }

  private resize(): void {
    const w = Math.max(1, this.host.clientWidth);
    const h = Math.max(1, this.host.clientHeight);
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    this.labelRenderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    if (this.layout) this.fitCamera();
    if (this.spec) {
      const key = this.spec.layout + '|' + this.narrow() + '|' + this.spec.labels.join('|');
      if (key !== this.labelsKey) {
        this.buildLabels(this.spec.labels);
        this.labelsKey = key;
        const glow = this.spec.glow && this.spec.glow.length ? new Set(this.spec.glow) : null;
        this.labelEls.forEach((el, p) => {
          el.classList.toggle('is-glow', !!glow && glow.has(p));
          el.classList.toggle('is-dim', !!glow && !glow.has(p));
        });
      }
    }
  }

  private loop = (): void => {
    this.raf = requestAnimationFrame(this.loop);
    const dt = Math.min(0.05, this.clock.getDelta());
    if (this.t < 1) this.t = Math.min(1, this.t + dt / 0.7);
    const e = easeInOut(this.t);
    const pulse = 0.75 + 0.25 * Math.sin(this.clock.elapsedTime * 3);
    for (const bar of this.bars) {
      const h = bar.from + (bar.to - bar.from) * e;
      const mag = Math.max(Math.abs(h), 0.001);
      bar.mesh.scale.y = mag;
      bar.mesh.position.y = h / 2;
      const col = h >= 0 ? SKY : ROSE;
      bar.mesh.material.color.copy(col);
      bar.mesh.material.emissive.copy(col);
      if (bar.mesh.userData.hover) {
        bar.mesh.material.emissive.copy(AMBER);
        bar.mesh.material.emissiveIntensity = 0.55;
      } else if (bar.mesh.userData.glow) bar.mesh.material.emissiveIntensity = 0.45 + 0.35 * pulse;
      else bar.mesh.material.emissiveIntensity = bar.mesh.material.opacity < 1 ? 0.05 : 0.1;
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this.labelRenderer.render(this.scene, this.camera);
  };
}

function easeInOut(t: number): number {
  return t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
}
