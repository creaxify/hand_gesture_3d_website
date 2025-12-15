import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';

// --- CONFIGURATION ---
const CONFIG = {
    particleCount: 20000,
    baseSize: 2.0,
    camFov: 60,
    galaxyRadius: 20,
    branches: 3,
    spin: 1,
    randomness: 0.5,
    randomnessPower: 3,
    insideColor: new THREE.Color('#ff6030'),
    outsideColor: new THREE.Color('#1b3984')
};

// --- STATE ---
const state = {
    mode: 'camera',
    rotationX: 0,
    rotationY: 0,
    zoom: 1,
    isLoaded: false
};

// Error logging
const logError = (msg) => {
    const el = document.getElementById('error-log');
    if (el) {
        el.style.display = 'block';
        el.innerText += "ERROR: " + msg + "\n";
    }
    console.error(msg);
    document.getElementById('loading').innerText = "Error: " + msg;
};
window.onerror = function (message) { logError(message); };

// --- DOM ELEMENTS ---
const canvas = document.getElementById('canvas');
const video = document.getElementById('webcam');
const loading = document.getElementById('loading');
const statsDisplay = document.getElementById('stats-display');

// --- THREE.JS SETUP ---
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(CONFIG.camFov, window.innerWidth / window.innerHeight, 0.1, 1000);
camera.position.z = 40;
camera.position.y = 20;
camera.lookAt(0, 0, 0);

const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.enableZoom = true;
controls.autoRotate = true;
controls.autoRotateSpeed = 0.5;

// --- GALAXY GENERATOR ---
const geometry = new THREE.BufferGeometry();
const positions = new Float32Array(CONFIG.particleCount * 3);
const colors = new Float32Array(CONFIG.particleCount * 3);
const scales = new Float32Array(CONFIG.particleCount);
const randomness = new Float32Array(CONFIG.particleCount * 3);

for (let i = 0; i < CONFIG.particleCount; i++) {
    const i3 = i * 3;

    // Radius
    const radius = Math.random() * CONFIG.galaxyRadius;
    const spinAngle = radius * CONFIG.spin;
    const branchAngle = (i % CONFIG.branches) / CONFIG.branches * Math.PI * 2;

    const randomX = Math.pow(Math.random(), CONFIG.randomnessPower) * (Math.random() < 0.5 ? 1 : -1) * CONFIG.randomness * radius;
    const randomY = Math.pow(Math.random(), CONFIG.randomnessPower) * (Math.random() < 0.5 ? 1 : -1) * CONFIG.randomness * radius;
    const randomZ = Math.pow(Math.random(), CONFIG.randomnessPower) * (Math.random() < 0.5 ? 1 : -1) * CONFIG.randomness * radius;

    // Store Randomness for animation
    randomness[i3] = randomX;
    randomness[i3 + 1] = randomY;
    randomness[i3 + 2] = randomZ;

    positions[i3] = Math.cos(branchAngle + spinAngle) * radius + randomX;
    positions[i3 + 1] = randomY;
    positions[i3 + 2] = Math.sin(branchAngle + spinAngle) * radius + randomZ;

    // Color
    const mixedColor = CONFIG.insideColor.clone();
    mixedColor.lerp(CONFIG.outsideColor, radius / CONFIG.galaxyRadius);

    colors[i3] = mixedColor.r;
    colors[i3 + 1] = mixedColor.g;
    colors[i3 + 2] = mixedColor.b;

    scales[i] = Math.random();
}

geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
geometry.setAttribute('aScale', new THREE.BufferAttribute(scales, 1));
geometry.setAttribute('aRandomness', new THREE.BufferAttribute(randomness, 3));

// --- SHADER MATERIAL ---
const vertexShader = `
uniform float uTime;
uniform float uSize;
uniform float uZoom; // Hand scale
uniform float uTwist; // Hand rotation influence

attribute float aScale;
attribute vec3 aRandomness;
varying vec3 vColor;

void main() {
    vec4 modelPosition = modelMatrix * vec4(position, 1.0);
    
    // Spin Animation
    float angle = atan(modelPosition.x, modelPosition.z);
    float distanceToCenter = length(modelPosition.xz);
    float angleOffset = (1.0 / distanceToCenter) * uTime * 2.0;
    
    // Add Hand Twist
    angleOffset += distanceToCenter * uTwist * 0.05;
    
    angle += angleOffset;
    
    modelPosition.x = cos(angle) * distanceToCenter;
    modelPosition.z = sin(angle) * distanceToCenter;
    
    // Random float bobbing
    modelPosition.y += sin(uTime + modelPosition.x) * 0.5;

    // Hand Zoom
    modelPosition.xyz *= uZoom;

    vec4 viewPosition = viewMatrix * modelPosition;
    vec4 projectedPosition = projectionMatrix * viewPosition;
    gl_Position = projectedPosition;

    gl_PointSize = uSize * aScale;
    gl_PointSize *= (100.0 / -viewPosition.z);
    
    vColor = color;
}
`;

const fragmentShader = `
varying vec3 vColor;

void main() {
    // Disc pattern
    float strength = distance(gl_PointCoord, vec2(0.5));
    strength = 1.0 - strength;
    strength = pow(strength, 10.0);

    vec3 color = vColor;
    
    gl_FragColor = vec4(color, strength);
}
`;

const material = new THREE.ShaderMaterial({
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    vertexColors: true,
    vertexShader,
    fragmentShader,
    uniforms: {
        uTime: { value: 0 },
        uSize: { value: 20 * renderer.getPixelRatio() },
        uZoom: { value: 1.0 },
        uTwist: { value: 0.0 }
    }
});

const points = new THREE.Points(geometry, material);
scene.add(points);

// --- MEDIAPIPE ---
let handLandmarker = undefined;
let webcamRunning = false;
let lastVideoTime = -1;

const createHandLandmarker = async () => {
    try {
        const vision = await FilesetResolver.forVisionTasks(
            "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/wasm"
        );
        handLandmarker = await HandLandmarker.createFromOptions(vision, {
            baseOptions: {
                modelAssetPath: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
                delegate: "GPU"
            },
            runningMode: "VIDEO",
            numHands: 2
        });
        loading.innerText = "Galaxy Ready! Move hands to rotate.";
        setTimeout(() => { loading.style.opacity = 0; }, 2000);
        state.isLoaded = true;
        startWebcam();
    } catch (e) {
        logError(e);
    }
};

function startWebcam() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        return;
    }
    navigator.mediaDevices.getUserMedia({ video: true }).then((stream) => {
        video.srcObject = stream;
        video.addEventListener("loadeddata", () => {
            webcamRunning = true;
            document.getElementById('webcam').classList.add('active');
        });
    }).catch(err => {
        console.error(err);
        loading.innerText = "Camera Denied. Using Mouse.";
        state.mode = 'mouse';
    });
}

// Scroll State
let isGrabScrolling = false;
let grabStartHandY = 0;
let grabStartPageY = 0;

function processGestures(results) {
    if (results.landmarks && results.landmarks.length > 0) {
        const landmarks = results.landmarks[0];

        // 1. PINCH DETECTION (Thumb Tip 4 vs Index Tip 8)
        const thumb = landmarks[4];
        const index = landmarks[8];
        const pinchDist = Math.hypot(thumb.x - index.x, thumb.y - index.y);
        const isPinching = pinchDist < 0.06;

        const handY = landmarks[9].y; // Use middle finger knuckle as anchor
        const handX = landmarks[9].x;

        // SCROLL LOGIC
        if (isPinching) {
            if (!isGrabScrolling) {
                // Start Grab
                isGrabScrolling = true;
                grabStartHandY = handY;
                grabStartPageY = window.scrollY;
                document.body.style.cursor = 'grabbing';
            } else {
                // Dragging
                const deltaY = handY - grabStartHandY;
                // Sensitivity: Move hand 10% screen -> Scroll 500px?
                // Hand Y goes 0 (top) to 1 (bottom).
                // If Hand moves DOWN (positive delta), we want to scroll UP (drag content down)? 
                // Normally "drag to scroll" (touch style): Move finger UP -> Scroll Down.
                // Move finger DOWN -> Scroll Up.
                // Let's invert delta.
                const scrollSensitivity = 5000;
                window.scrollTo(0, grabStartPageY + (deltaY * scrollSensitivity));
            }

            // While pinching, maybe reduce other effects to avoid dizziness?
            material.uniforms.uZoom.value = THREE.MathUtils.lerp(material.uniforms.uZoom.value, 1.0, 0.1);

        } else {
            // RELEASE
            isGrabScrolling = false;
            document.body.style.cursor = 'default';

            // GESTURE MAPPING (Only when not scrolling)

            // Twist (X-axis)
            material.uniforms.uTwist.value = THREE.MathUtils.lerp(material.uniforms.uTwist.value, (handX - 0.5) * 10, 0.1);

            // Zoom (Spread)
            const pinky = landmarks[20];
            const spreadDist = Math.hypot(thumb.x - pinky.x, thumb.y - pinky.y);
            const targetZoom = THREE.MathUtils.mapLinear(spreadDist, 0.1, 0.4, 0.5, 1.5);
            material.uniforms.uZoom.value = THREE.MathUtils.lerp(material.uniforms.uZoom.value, targetZoom, 0.1);
        }

    } else {
        // Auto reset if no hands
        isGrabScrolling = false;
        material.uniforms.uTwist.value = THREE.MathUtils.lerp(material.uniforms.uTwist.value, 0, 0.05);
    }
}


// --- LOOP ---
const clock = new THREE.Clock();

function animate() {
    requestAnimationFrame(animate);
    const time = clock.getElapsedTime();
    material.uniforms.uTime.value = time;

    if (state.mode === 'camera' && webcamRunning && handLandmarker) {
        let startTimeMs = performance.now();
        if (lastVideoTime !== video.currentTime) {
            lastVideoTime = video.currentTime;
            const results = handLandmarker.detectForVideo(video, startTimeMs);
            processGestures(results);
        }
    } else if (state.mode === 'mouse') {
        // Mouse handling via listeners updating state if we want manual overrides
        // For now OrbitControls handles the view
    }

    controls.update();
    updateScrollInteraction(); // <--- Added this to link scroll to frame
    renderer.render(scene, camera);
    statsDisplay.innerText = "FPS: " + Math.round(1 / clock.getDelta());
}

// Init
createHandLandmarker();
animate();

window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
    material.uniforms.uSize.value = 20 * renderer.getPixelRatio();
});

// Update function to interpolate Scroll influence
function updateScrollInteraction() {
    // Normalised scroll 0 to 1 (approx based on document height)
    const currentScroll = window.scrollY; // Use global directly
    const maxScroll = document.body.scrollHeight - window.innerHeight;
    const scrollProgress = Math.min(Math.max(currentScroll / maxScroll, 0), 1);

    // 1. Camera Fly-through
    // Start at z=40, fly to z=10 at bottom
    // Also change Y: 20 -> 0
    const targetZ = 40 - (30 * scrollProgress);
    const targetY = 20 - (20 * scrollProgress);

    // Smooth Camera Move
    // We override OrbitControls if scrolling active? 
    // Actually OrbitControls fights with manual camera updates.
    // Let's rely on Scroll primarily for position, but let OrbitControls handle Rotation/Target?
    // Better: Update Camera Position directly and update OrbitControls target.

    camera.position.y = THREE.MathUtils.lerp(camera.position.y, targetY, 0.05);
    camera.position.z = THREE.MathUtils.lerp(camera.position.z, targetZ, 0.05);

    // 2. Galaxy Rotation TILT based on Scroll
    // Rotate scene or points group
    const targetRotX = scrollProgress * Math.PI * 0.5; // Tilt 90 degrees
    points.rotation.x = THREE.MathUtils.lerp(points.rotation.x, targetRotX, 0.05);
}

// Color Picker (Restored)
document.getElementById('color-picker').addEventListener('input', (e) => {
    CONFIG.insideColor.set(e.target.value);
    // Re-generate colors? Or easier: Update uniform for "Outside Color"?
    // Since colors are attributes, we must loop.
    const cAttr = geometry.attributes.color;
    for (let i = 0; i < CONFIG.particleCount; i++) {
        const i3 = i * 3;
        // Radius re-calc needed for mixed color...
        // Just cheat: Set ALL to single color for now or re-run buffer generator if performant
        // Simple hack: Just tint with a uniform? 
        // Let's assume user wants to change the CORE color basically.
        // We will just update colors array really fast:
        const mx = CONFIG.insideColor.clone();
        mx.lerp(CONFIG.outsideColor, scales[i]); // rough approx
        cAttr.array[i3] = mx.r;
        cAttr.array[i3 + 1] = mx.g;
        cAttr.array[i3 + 2] = mx.b;
    }
    cAttr.needsUpdate = true;
});
