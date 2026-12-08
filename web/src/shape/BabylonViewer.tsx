// Shows a .glb (the exact file the Download GLB button gives) with Babylon.js: PBR materials lit by a sky that is drawn
// here and captured once as the environment (the site's CSP blocks Babylon's CDN environment files), a sun with soft
// shadows, and a turntable camera. Loaded lazily: the 3D library downloads only when a model is shown.
import { useEffect, useRef } from 'react';
// Deep imports keep the chunk to what is used (the package root pulls in all of Babylon).
import { ArcRotateCamera } from '@babylonjs/core/Cameras/arcRotateCamera';
import { Engine } from '@babylonjs/core/Engines/engine';
import { DirectionalLight } from '@babylonjs/core/Lights/directionalLight';
import { HemisphericLight } from '@babylonjs/core/Lights/hemisphericLight';
import { ShadowGenerator } from '@babylonjs/core/Lights/Shadows/shadowGenerator';
import { LoadAssetContainerAsync } from '@babylonjs/core/Loading/sceneLoader';
import type { AssetContainer } from '@babylonjs/core/assetContainer';
import { ImageProcessingConfiguration } from '@babylonjs/core/Materials/imageProcessingConfiguration';
import { PBRMaterial } from '@babylonjs/core/Materials/PBR/pbrMaterial';
import { StandardMaterial } from '@babylonjs/core/Materials/standardMaterial';
import { DynamicTexture } from '@babylonjs/core/Materials/Textures/dynamicTexture';
import { RenderTargetTexture } from '@babylonjs/core/Materials/Textures/renderTargetTexture';
import { Color3, Color4 } from '@babylonjs/core/Maths/math.color';
import { Vector3 } from '@babylonjs/core/Maths/math.vector';
import type { AbstractMesh } from '@babylonjs/core/Meshes/abstractMesh';
import { CreateDisc } from '@babylonjs/core/Meshes/Builders/discBuilder';
import { CreateSphere } from '@babylonjs/core/Meshes/Builders/sphereBuilder';
import { ReflectionProbe } from '@babylonjs/core/Probes/reflectionProbe';
import { Scene } from '@babylonjs/core/scene';
import '@babylonjs/loaders/glTF/2.0';

function skyTexture(scene: Scene) {
  const texture = new DynamicTexture('sky', { width: 512, height: 256 }, scene, false);
  const context = texture.getContext() as CanvasRenderingContext2D;
  const gradient = context.createLinearGradient(0, 0, 0, 256);
  gradient.addColorStop(0, '#dfe8f5');
  gradient.addColorStop(0.45, '#c9d3e0');
  gradient.addColorStop(0.52, '#8c919a');
  gradient.addColorStop(1, '#3a3d44');
  context.fillStyle = gradient;
  context.fillRect(0, 0, 512, 256);
  // soft light panels, so shiny paint and metal catch highlights
  context.fillStyle = 'rgba(255,255,255,0.95)';
  for (const [x, y, w, h] of [[60, 30, 110, 40], [300, 20, 150, 46], [200, 70, 70, 26]]) {
    context.beginPath();
    context.roundRect(x, y, w, h, 12);
    context.fill();
  }
  texture.update();
  return texture;
}

export default function BabylonViewer({ glb }: { glb: Uint8Array }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const engine = new Engine(canvas, true, { preserveDrawingBuffer: false, stencil: true, antialias: true }, true);
    const scene = new Scene(engine);
    scene.clearColor = new Color4(0, 0, 0, 0);
    scene.imageProcessingConfiguration.toneMappingEnabled = true;
    scene.imageProcessingConfiguration.toneMappingType = ImageProcessingConfiguration.TONEMAPPING_ACES;
    scene.imageProcessingConfiguration.exposure = 1.1;

    const camera = new ArcRotateCamera('camera', -Math.PI / 2 - 0.65, 1.05, 1, Vector3.Zero(), scene);
    camera.attachControl(canvas, true);
    camera.wheelDeltaPercentage = 0.02;
    camera.panningSensibility = 0;
    camera.lowerBetaLimit = 0.15;
    camera.upperBetaLimit = Math.PI / 2 + 0.25;
    camera.useAutoRotationBehavior = true;
    if (camera.autoRotationBehavior) {
      camera.autoRotationBehavior.idleRotationSpeed = 0.25;
      camera.autoRotationBehavior.idleRotationWaitTime = 4000;
    }

    const sky = CreateSphere('sky', { diameter: 400, segments: 24, sideOrientation: 1 }, scene);
    const skyMaterial = new StandardMaterial('sky', scene);
    skyMaterial.disableLighting = true;
    skyMaterial.emissiveTexture = skyTexture(scene);
    skyMaterial.backFaceCulling = false;
    sky.material = skyMaterial;
    sky.infiniteDistance = true;
    sky.isPickable = false;
    const probe = new ReflectionProbe('environment', 256, scene);
    probe.renderList?.push(sky);
    probe.refreshRate = RenderTargetTexture.REFRESHRATE_RENDER_ONCE;
    scene.environmentTexture = probe.cubeTexture;
    scene.environmentIntensity = 0.9;

    const hemi = new HemisphericLight('fill', new Vector3(0, 1, 0), scene);
    hemi.intensity = 0.25;
    hemi.groundColor = new Color3(0.25, 0.25, 0.28);
    const sun = new DirectionalLight('sun', new Vector3(-0.55, -1, 0.6), scene);
    sun.intensity = 2.2;
    const shadows = new ShadowGenerator(1024, sun);
    shadows.useBlurExponentialShadowMap = true;
    shadows.blurKernel = 24;
    shadows.setDarkness(0.35);

    let container: AssetContainer | null = null;
    let disposed = false;
    LoadAssetContainerAsync(glb, scene, { pluginExtension: '.glb' }).then(loaded => {
      if (disposed) { loaded.dispose(); return; }
      container = loaded;
      loaded.addAllToScene();
      const meshes = loaded.meshes.filter((mesh: AbstractMesh) => mesh.getTotalVertices() > 0);
      for (const mesh of meshes) {
        shadows.addShadowCaster(mesh);
        mesh.receiveShadows = true;
        const material = mesh.material;
        if (material instanceof PBRMaterial) material.realTimeFiltering = true;
      }
      let min = new Vector3(Infinity, Infinity, Infinity), max = new Vector3(-Infinity, -Infinity, -Infinity);
      for (const mesh of meshes) {
        mesh.computeWorldMatrix(true);
        const box = mesh.getBoundingInfo().boundingBox;
        min = Vector3.Minimize(min, box.minimumWorld);
        max = Vector3.Maximize(max, box.maximumWorld);
      }
      const center = min.add(max).scale(0.5), size = max.subtract(min).length() || 1;
      camera.setTarget(center);
      camera.radius = size * 1.25;
      camera.lowerRadiusLimit = size * 0.4;
      camera.upperRadiusLimit = size * 4;
      camera.minZ = size * 0.01;
      camera.maxZ = 1000;
      sun.position = center.add(new Vector3(size, size * 2, -size));
      const ground = CreateDisc('ground', { radius: size * 0.75, tessellation: 64 }, scene);
      ground.rotation.x = Math.PI / 2;
      ground.position.y = min.y - size * 0.002;
      const groundMaterial = new PBRMaterial('ground', scene);
      groundMaterial.albedoColor = new Color3(0.32, 0.33, 0.36);
      groundMaterial.metallic = 0;
      groundMaterial.roughness = 0.95;
      groundMaterial.alpha = 0.92;
      ground.material = groundMaterial;
      ground.receiveShadows = true;
    }).catch(() => { /* the parent shows the file download either way */ });

    engine.runRenderLoop(() => scene.render());
    const resize = new ResizeObserver(() => engine.resize());
    resize.observe(canvas);
    return () => {
      disposed = true;
      resize.disconnect();
      container?.dispose();
      scene.dispose();
      engine.dispose();
    };
  }, [glb]);

  return <canvas ref={canvasRef} className="shape-babylon" style={{ width: '100%', height: '100%', display: 'block', touchAction: 'none' }} />;
}
