export interface ShapeInfo { triangles: number; parts: number; genus: number; volume: number; area: number; size: [number, number, number]; watertight: boolean; materials?: number }
export interface ShapeMaterial { name: string; color: string; finish: string; metal: number; rough: number; alpha: number; glow: string | null }
export interface ShapeLayer { name: string; material: ShapeMaterial; vertices: Float32Array; triangles: Uint32Array }
export interface ShapeMesh { vertices: Float32Array; triangles: Uint32Array; layers: ShapeLayer[]; info: ShapeInfo }
export function createEngine(module: () => Promise<unknown>): Promise<{ run(source: string, options?: { detail?: number; simplify?: number }): ShapeMesh }>;
export function toStl(mesh: Pick<ShapeMesh, 'vertices' | 'triangles'>, name?: string): Uint8Array<ArrayBuffer>;
export function toShaded(mesh: Pick<ShapeMesh, 'vertices' | 'triangles'>, crease?: number): { positions: Float32Array<ArrayBuffer>; normals: Float32Array<ArrayBuffer> };
export class ShapeError extends Error { line: number }
export function toGlb(mesh: Pick<ShapeMesh, 'vertices' | 'triangles'> & { layers?: ShapeLayer[] }, options?: { name?: string; crease?: number }): Uint8Array<ArrayBuffer>;
export const COLORS: Record<string, string>;
export const FINISHES: Record<string, { metal: number; rough: number; alpha?: number; glow?: boolean }>;
