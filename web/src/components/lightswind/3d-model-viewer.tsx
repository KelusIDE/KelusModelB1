// From Lightswind UI's 3d-model-viewer (MIT, lightswind.com), changed for this site. The original opens GLB, FBX and OBJ files by URL and lights them
// with a picture from an outside CDN. This one shows a mesh already in memory and draws its own lights, because the site's CSP allows no such download.
import { useEffect, useMemo, useRef, useState, type RefObject } from 'react';
import { Canvas, useThree } from '@react-three/fiber';
import { ContactShadows, Environment, Lightformer, OrbitControls } from '@react-three/drei';
import * as THREE from 'three';

export interface ViewerProps {
  /** Three numbers per triangle corner, in any unit, with Z up. */
  positions: Float32Array;
  normals: Float32Array;
  color?: string;
}

const isTouch = typeof window !== 'undefined' && ('ontouchstart' in window || navigator.maxTouchPoints > 0);
const quiet = () => typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches;

// Models arrive in millimetres at any size. The scene always holds one that fits a ball of diameter 1, standing on its floor.
function toScene(positions: Float32Array, normals: Float32Array) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions.slice(), 3));
  geometry.setAttribute('normal', new THREE.BufferAttribute(normals.slice(), 3));
  geometry.rotateX(-Math.PI / 2);
  geometry.center();
  geometry.computeBoundingBox();
  const size = geometry.boundingBox!.getSize(new THREE.Vector3()).length() || 1;
  geometry.scale(1 / size, 1 / size, 1 / size);
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  return { geometry, floor: geometry.boundingBox!.min.y };
}

// Shadows only change with the model, and big models are slow to draw twice, so they are redrawn once per model and not every frame.
function RedrawShadows({ geometry }: { geometry: THREE.BufferGeometry }) {
  const { gl, invalidate } = useThree();
  useEffect(() => {
    gl.shadowMap.autoUpdate = false;
    gl.shadowMap.needsUpdate = true;
    invalidate();
  }, [geometry, gl, invalidate]);
  return null;
}

// Seen from low at the side, a flat thing (a tag, a coaster) is a thin line. The flatter the model, the more the camera looks down on it,
// until someone turns it by hand.
function Frame({ geometry, held }: { geometry: THREE.BufferGeometry; held: RefObject<boolean> }) {
  const { camera, invalidate } = useThree();
  const controls = useThree(state => state.controls) as { update?: () => void } | null;
  useEffect(() => {
    if (held.current) return;
    const size = geometry.boundingBox!.getSize(new THREE.Vector3());
    const flat = size.y / Math.max(size.x, size.z, 1e-6);
    const above = THREE.MathUtils.degToRad(20 + 35 * Math.min(1, Math.max(0, (0.4 - flat) / 0.3)));
    const at = new THREE.Spherical().setFromVector3(camera.position);
    at.phi = Math.PI / 2 - above;
    camera.position.setFromSpherical(at);
    camera.lookAt(0, 0, 0);
    controls?.update?.();
    invalidate();
  }, [geometry, camera, controls, invalidate, held]);
  return null;
}

export default function ModelViewer({ positions, normals, color = '#d9bd99' }: ViewerProps) {
  const { geometry, floor } = useMemo(() => toScene(positions, normals), [positions, normals]);
  useEffect(() => () => geometry.dispose(), [geometry]);

  // It turns by itself until someone takes hold of it, and only while it is on screen.
  const [turning, setTurning] = useState(() => !isTouch && !quiet());
  const [visible, setVisible] = useState(true);
  const held = useRef(false);
  const holder = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const watcher = new IntersectionObserver(([entry]) => setVisible(entry.isIntersecting));
    watcher.observe(holder.current!);
    return () => watcher.disconnect();
  }, []);

  return (
    <div ref={holder} style={{ width: '100%', height: '100%' }}>
      <Canvas shadows="percentage" frameloop="demand" dpr={[1, 2]} camera={{ fov: 30, position: [1.1, 0.7, 1.55], near: 0.01, far: 100 }}>
        <Environment resolution={128} environmentIntensity={0.55}>
          <Lightformer form="rect" intensity={3} position={[0, 4, 1]} scale={[6, 4, 1]} target={[0, 0, 0]} />
          <Lightformer form="rect" intensity={1.5} position={[-4, 1, 3]} scale={[3, 5, 1]} target={[0, 0, 0]} />
          <Lightformer form="rect" intensity={2} position={[4, 1, -3]} scale={[3, 5, 1]} target={[0, 0, 0]} />
          <Lightformer form="rect" intensity={0.5} position={[0, -3, 0]} scale={[6, 6, 1]} target={[0, 0, 0]} />
        </Environment>
        <ambientLight intensity={0.25} />
        <directionalLight
          position={[1.5, 2.5, 1.5]}
          intensity={1.7}
          castShadow
          shadow-mapSize={[2048, 2048]}
          shadow-bias={-0.0004}
          shadow-normalBias={0.008}
          shadow-camera-left={-0.8}
          shadow-camera-right={0.8}
          shadow-camera-top={0.8}
          shadow-camera-bottom={-0.8}
          shadow-camera-near={0.5}
          shadow-camera-far={7}
        />
        <directionalLight position={[-2, 1, 2]} intensity={0.45} />
        <directionalLight position={[0, 2, -2.5]} intensity={0.7} />
        <mesh geometry={geometry} castShadow receiveShadow>
          <meshStandardMaterial color={color} roughness={0.52} metalness={0.02} />
        </mesh>
        <ContactShadows key={geometry.uuid} position={[0, floor - 0.002, 0]} opacity={0.5} scale={3} blur={2.2} far={1.1} resolution={512} frames={1} />
        <RedrawShadows geometry={geometry} />
        <Frame geometry={geometry} held={held} />
        <OrbitControls
          makeDefault
          enablePan={false}
          enableDamping={false}
          minDistance={0.7}
          maxDistance={7}
          autoRotate={turning && visible}
          autoRotateSpeed={2.4}
          onStart={() => { held.current = true; setTurning(false); }}
        />
      </Canvas>
    </div>
  );
}
