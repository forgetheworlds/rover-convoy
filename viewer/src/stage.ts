// Three.js view of the MuJoCo model. The rovers and the cargo are built from the
// compiled model arrays (geom types, sizes, positions, colours) so what is drawn
// is the model the solver used; each frame their transforms come from
// mj_kinematics on the recorded qpos. The terrain is the ridge the Python
// environment writes into the model's height field (see terrain.ts), not a
// separate art asset.

import * as THREE from 'three';
import type { MjData, MjModel } from '@mujoco/mujoco';
import type { Course } from './terrain';

export type FreeCam = { azimuth: number; elevation: number; distance: number };

const MJ_GEOM_PLANE = 0;
const MJ_GEOM_HFIELD = 1;
const MJ_GEOM_SPHERE = 2;
const MJ_GEOM_CAPSULE = 3;
const MJ_GEOM_ELLIPSOID = 4;
const MJ_GEOM_CYLINDER = 5;
const MJ_GEOM_BOX = 6;
const MJ_GEOM_MESH = 7;

const tmpM4 = new THREE.Matrix4();
const tmpV = new THREE.Vector3();

export class Stage {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera: THREE.PerspectiveCamera;

  private geoms: Array<{ mesh: THREE.Mesh; geomId: number }> = [];
  private world = new THREE.Group();
  private owned: THREE.BufferGeometry[] = [];
  private materials = new Map<string, THREE.Material>();
  private key: THREE.DirectionalLight;
  private fill: THREE.DirectionalLight;
  private hemi: THREE.HemisphereLight;
  private course: Course | null = null;
  private routeMaterial: THREE.LineBasicMaterial;
  private corridorMaterial: THREE.LineBasicMaterial;

  constructor(container: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.toneMappingExposure = 1.0;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.domElement.className = 'stage-canvas';
    container.appendChild(this.renderer.domElement);

    this.camera = new THREE.PerspectiveCamera(42, 1, 0.05, 500);
    this.camera.up.set(0, 0, 1);

    this.scene.background = new THREE.Color(0xf8f9fb);
    this.scene.fog = new THREE.Fog(0xf8f9fb, 30, 150);
    this.scene.add(this.world);

    this.hemi = new THREE.HemisphereLight(0xffffff, 0x9aa0a6, 1.25);
    this.scene.add(this.hemi);

    this.key = new THREE.DirectionalLight(0xfff4e4, 2.2);
    this.key.castShadow = true;
    this.key.shadow.mapSize.set(2048, 2048);
    this.key.shadow.camera.near = 0.5;
    this.key.shadow.camera.far = 40;
    this.key.shadow.camera.left = -7;
    this.key.shadow.camera.right = 7;
    this.key.shadow.camera.top = 7;
    this.key.shadow.camera.bottom = -7;
    this.key.shadow.bias = -0.0008;
    this.key.shadow.normalBias = 0.02;
    this.scene.add(this.key, this.key.target);

    this.fill = new THREE.DirectionalLight(0xdfe7ef, 0.45);
    this.scene.add(this.fill);

    this.routeMaterial = new THREE.LineBasicMaterial({ color: 0x141920, transparent: true, opacity: 0.55 });
    this.corridorMaterial = new THREE.LineBasicMaterial({ color: 0x0e6b74, transparent: true, opacity: 0.35 });

    this.resize();
  }

  resize(): void {
    const el = this.renderer.domElement.parentElement;
    const w = el ? el.clientWidth : 1;
    const h = el ? el.clientHeight : 1;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / Math.max(1, h);
    this.camera.updateProjectionMatrix();
  }

  private material(model: MjModel, geomId: number): THREE.MeshStandardMaterial | null {
    const matId = Number(model.geom_matid[geomId]);
    const rgba = model.geom_rgba as Float64Array;
    let r = rgba[geomId * 4];
    let g = rgba[geomId * 4 + 1];
    let b = rgba[geomId * 4 + 2];
    let a = rgba[geomId * 4 + 3];
    let roughness = 0.62;
    let metallic = 0.0;
    if (matId >= 0) {
      const mr = model.mat_rgba as Float64Array;
      r = mr[matId * 4];
      g = mr[matId * 4 + 1];
      b = mr[matId * 4 + 2];
      a = mr[matId * 4 + 3];
      roughness = Number(model.mat_roughness[matId]);
      metallic = Number(model.mat_metallic[matId]);
    }
    if (a < 0.01) return null;
    const key = `${r.toFixed(3)},${g.toFixed(3)},${b.toFixed(3)},${a.toFixed(3)},${roughness.toFixed(3)}`;
    const hit = this.materials.get(key);
    if (hit) return hit as THREE.MeshStandardMaterial;
    const material = new THREE.MeshStandardMaterial({
      color: new THREE.Color().setRGB(r, g, b, THREE.SRGBColorSpace),
      roughness,
      metalness: metallic,
      transparent: a < 0.999,
      opacity: a,
    });
    this.materials.set(key, material);
    return material;
  }

  setModel(model: MjModel, data: MjData, course: Course): void {
    this.world.clear();
    for (const geo of this.owned) geo.dispose();
    this.owned = [];
    for (const m of this.materials.values()) m.dispose();
    this.materials.clear();
    this.geoms = [];
    this.course = course;

    const terrain = new THREE.Mesh(course.terrain, course.terrainMaterial);
    terrain.receiveShadow = true;
    this.world.add(terrain);

    const route = new THREE.Line(course.route, this.routeMaterial);
    const corridor = new THREE.LineSegments(course.corridor, this.corridorMaterial);
    this.world.add(route, corridor);

    for (let g = 0; g < Number(model.ngeom); g++) {
      const type = Number(model.geom_type[g]);
      if (type === MJ_GEOM_HFIELD) continue; // drawn from the ridge, see terrain.ts
      const size = [model.geom_size[g * 3], model.geom_size[g * 3 + 1], model.geom_size[g * 3 + 2]];
      let geo: THREE.BufferGeometry | null = null;
      switch (type) {
        case MJ_GEOM_PLANE:
          geo = new THREE.PlaneGeometry(size[0] * 2, size[1] * 2);
          break;
        case MJ_GEOM_SPHERE:
          geo = new THREE.SphereGeometry(size[0], 28, 18);
          break;
        case MJ_GEOM_CAPSULE:
          geo = new THREE.CapsuleGeometry(size[0], size[1] * 2, 8, 20);
          geo.rotateX(Math.PI / 2);
          break;
        case MJ_GEOM_CYLINDER:
          geo = new THREE.CylinderGeometry(size[0], size[0], size[1] * 2, 28);
          geo.rotateX(Math.PI / 2);
          break;
        case MJ_GEOM_BOX:
          geo = new THREE.BoxGeometry(size[0] * 2, size[1] * 2, size[2] * 2);
          break;
        case MJ_GEOM_ELLIPSOID:
          geo = new THREE.SphereGeometry(1, 28, 18);
          geo.scale(size[0], size[1], size[2]);
          break;
        default:
          continue;
      }
      if (!geo) continue;
      const material = this.material(model, g);
      if (!material) { geo.dispose(); continue; }
      this.owned.push(geo);
      const mesh = new THREE.Mesh(geo, material);
      mesh.matrixAutoUpdate = false;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      this.world.add(mesh);
      this.geoms.push({ mesh, geomId: g });
    }
    this.update(data);
  }

  update(data: MjData): void {
    const xpos = data.geom_xpos as Float64Array;
    const xmat = data.geom_xmat as Float64Array;
    for (const { mesh, geomId } of this.geoms) {
      const p = geomId * 3;
      const m = geomId * 9;
      tmpM4.set(
        xmat[m], xmat[m + 1], xmat[m + 2], xpos[p],
        xmat[m + 3], xmat[m + 4], xmat[m + 5], xpos[p + 1],
        xmat[m + 6], xmat[m + 7], xmat[m + 8], xpos[p + 2],
        0, 0, 0, 1,
      );
      mesh.matrix.copy(tmpM4);
      mesh.matrixWorldNeedsUpdate = true;
    }
    // Keep the shadow light on the convoy.
    const qpos = data.qpos as Float64Array;
    const cx = 0.5 * (qpos[0] + qpos[20]);
    const cy = 0.5 * (qpos[1] + qpos[21]);
    this.key.position.set(cx + 5, cy - 6, 12);
    this.key.target.position.set(cx, cy, 0);
    this.key.target.updateMatrixWorld();
    this.fill.position.set(cx - 8, cy + 8, 6);
    this.fill.target.position.set(cx, cy, 0);
    this.fill.target.updateMatrixWorld();
  }

  /** `course` frames the whole route; `chase` follows the two rovers. */
  aim(mode: 'course' | 'chase', data: MjData): void {
    if (!this.course) return;
    const { xMin, xMax, yMin, yMax } = this.course.bounds;
    if (mode === 'course') {
      const cx = (xMin + xMax) / 2;
      const cy = (yMin + yMax) / 2;
      const span = Math.max(xMax - xMin, (yMax - yMin) * 1.6);
      this.camera.position.set(cx - span * 0.42, cy - span * 0.55, Math.max(14, span * 0.52));
      this.camera.lookAt(cx, cy, 0);
      this.camera.updateProjectionMatrix();
      return;
    }
    const q = data.qpos as Float64Array;
    const lead = new THREE.Vector3(q[0], q[1], q[2]);
    const follow = new THREE.Vector3(q[20], q[21], q[22]);
    const centre = lead.clone().add(follow).multiplyScalar(0.5);
    // Average heading from the lead body's quaternion (w, x, y, z).
    const w = q[3], x = q[4], y = q[5], z = q[6];
    const yaw = Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
    const dir = new THREE.Vector3(Math.cos(yaw), Math.sin(yaw), 0);
    const perp = new THREE.Vector3(-dir.y, dir.x, 0);
    tmpV.copy(centre).addScaledVector(dir, -18).addScaledVector(perp, 4.2).add(new THREE.Vector3(0, 0, 8.5));
    this.camera.position.copy(tmpV);
    this.camera.lookAt(centre.x, centre.y, centre.z + 0.9);
    this.camera.updateProjectionMatrix();
  }

  render(): void {
    this.renderer.render(this.scene, this.camera);
  }

  dispose(): void {
    this.renderer.dispose();
  }
}
