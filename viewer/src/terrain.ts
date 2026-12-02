// The course: the terrain ridge the Python environment writes into the height
// field, the route the rovers follow, and the corridor edges. The ridge formula
// is environment.py's reset(): height = tan(slope) * sigma * sqrt(e) at
// crest_x, sigma = 3.9 m, station = x forward and span - x in reverse.

import * as THREE from 'three';
import type { RouteData } from './assets';
import { unpackFloat } from './assets';

const SIGMA = 3.9;
const CORRIDOR = 0.80;

export type Course = {
  terrain: THREE.BufferGeometry;
  terrainMaterial: THREE.MeshStandardMaterial;
  route: THREE.BufferGeometry;
  corridor: THREE.BufferGeometry;
  bounds: { xMin: number; xMax: number; yMin: number; yMax: number };
  heightAt: (x: number) => number;
};

export function buildCourse(route: RouteData, reverse: boolean): Course {
  const xy = unpackFloat(route.xy);
  const points = xy.length / 2;
  const x = new Float64Array(points);
  const y = new Float64Array(points);
  for (let i = 0; i < points; i++) {
    x[i] = xy[i * 2];
    y[i] = xy[i * 2 + 1];
  }

  const span = Number(route.span);
  const slope = Number(route.scenario.slope_deg);
  const crestX = Number(route.scenario.crest_x);
  const ridge = Math.tan((slope * Math.PI) / 180) * SIGMA * Math.sqrt(Math.E);
  const heightAt = (wx: number): number => {
    const station = reverse ? span - wx : wx;
    return ridge * Math.exp(-0.5 * ((station - crestX) / SIGMA) ** 2);
  };

  let xMin = Infinity;
  let xMax = -Infinity;
  let yMin = Infinity;
  let yMax = -Infinity;
  for (let i = 0; i < points; i++) {
    xMin = Math.min(xMin, x[i]);
    xMax = Math.max(xMax, x[i]);
    yMin = Math.min(yMin, y[i]);
    yMax = Math.max(yMax, y[i]);
  }
  // The camera frames the route; the ground runs well past it and fades in fog.
  const routeBounds = { xMin: xMin - 4, xMax: xMax + 4, yMin: yMin - 4, yMax: yMax + 4 };
  xMin -= 70;
  xMax += 70;
  yMin -= 70;
  yMax += 70;

  // Terrain: a grid over the course bounds, z from the ridge.
  const nx = 600;
  const ny = 12;
  const positions = new Float32Array((nx + 1) * (ny + 1) * 3);
  let k = 0;
  for (let j = 0; j <= ny; j++) {
    const wy = yMin + ((yMax - yMin) * j) / ny;
    for (let i = 0; i <= nx; i++) {
      const wx = xMin + ((xMax - xMin) * i) / nx;
      positions[k++] = wx;
      positions[k++] = wy;
      positions[k++] = heightAt(wx);
    }
  }
  const index: number[] = [];
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const a = j * (nx + 1) + i;
      const b = a + 1;
      const c = a + (nx + 1);
      const d = c + 1;
      index.push(a, b, c, b, d, c);
    }
  }
  const terrain = new THREE.BufferGeometry();
  terrain.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  terrain.setIndex(index);
  terrain.computeVertexNormals();

  // Route and corridor: the route's own samples, offset along its normal.
  const yaw = unpackFloat(route.yaw);
  const stride = Math.max(1, Math.floor(points / 700));
  const routePts: THREE.Vector3[] = [];
  const leftPts: THREE.Vector3[] = [];
  const rightPts: THREE.Vector3[] = [];
  for (let i = 0; i < points; i += stride) {
    const nx2 = -Math.sin(yaw[i]);
    const ny2 = Math.cos(yaw[i]);
    const z = heightAt(x[i]) + 0.03;
    routePts.push(new THREE.Vector3(x[i], y[i], z));
    leftPts.push(new THREE.Vector3(x[i] + CORRIDOR * nx2, y[i] + CORRIDOR * ny2, z));
    rightPts.push(new THREE.Vector3(x[i] - CORRIDOR * nx2, y[i] - CORRIDOR * ny2, z));
  }

  return {
    terrain,
    terrainMaterial: new THREE.MeshStandardMaterial({ color: 0xe8e6df, roughness: 0.96, metalness: 0 }),
    route: new THREE.BufferGeometry().setFromPoints(routePts),
    corridor: new THREE.BufferGeometry().setFromPoints([...leftPts, ...rightPts]),
    bounds: routeBounds,
    heightAt,
  };
}
