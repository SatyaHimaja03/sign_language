// DOM Elements
const startBtn = document.getElementById('start-btn');
const stopBtn = document.getElementById('stop-btn');
const statusText = document.getElementById('status-text');
const translatedTextEl = document.getElementById('translated-text');
const logList = document.getElementById('log-list');

// We are migrating to In-Browser TensorFlow.js
let classifier;
let isModelLoaded = false;

// Custom ML Training UI
const trainBtn = document.getElementById('train-btn');
const saveModelBtn = document.getElementById('save-model-btn');
const clearModelBtn = document.getElementById('clear-model-btn');
const trainingCountText = document.getElementById('training-count-text');
const gestureSelector = document.getElementById('gesture-selector');

// Define the gestures we want to train
const ALL_GESTURES = [
    ...Array.from({length: 26}, (_, i) => String.fromCharCode(65 + i)), // A-Z
    ...Array.from({length: 10}, (_, i) => String(i + 1)), // 1-10
    "Hello", "Yes", "No", "Please", "Sorry", "Thank You", "Good", "Namaste", 
    "Clapping", "Heart", "Raise Hand", "Thumb Up", "Thumb Down", "Direction", 
    "Rock On", "Peace", "Hope", "Strength", "Mute", "Middle Finger"
];

// Populate Dropdown
ALL_GESTURES.forEach(g => {
    let opt = document.createElement('option');
    opt.value = g;
    opt.innerHTML = g;
    gestureSelector.appendChild(opt);
});

// Translation & Training State
let isTranslating = false;
let isTraining = false;
let lastTranslationTime = 0;
const TRANSLATION_COOLDOWN = 3000; // ms between speech triggers

// Current Predictions
let currentExpression = "Neutral";
let lastFaceTranslation = "";
let lastHandTranslation = "";

// Helper: Log message
function logMsg(msg) {
    console.log(msg);
    const li = document.createElement('li');
    li.textContent = `[${new Date().toLocaleTimeString()}] ${msg}`;
    logList.prepend(li); // add to top
}

// ==========================================
// 🧠 INITIALIZE TFJS KNN CLASSIFIER
// ==========================================
async function initializeModel() {
    logMsg("Initializing TensorFlow KNN Classifier...");
    classifier = knnClassifier.create();
    
    // Try to load a saved brain from localStorage
    loadModel();
    
    isModelLoaded = true;
    logMsg("✅ In-Browser AI Ready!");
}
initializeModel();

// ==========================================
// 💾 SAVE / LOAD MODEL TO BROWSER
// ==========================================
function saveModel() {
    if (!classifier || classifier.getNumClasses() === 0) {
        logMsg("⚠️ Brain is empty. Nothing to save.");
        return;
    }
    
    // Extract the dataset from the KNN classifier
    let dataset = classifier.getClassifierDataset();
    let datasetObj = {};
    Object.keys(dataset).forEach((key) => {
        let data = dataset[key].dataSync(); // Extract array from tensor
        // use Array.from() to safely make it JSON serializable
        datasetObj[key] = Array.from(data);
    });
    
    let jsonStr = JSON.stringify(datasetObj);
    localStorage.setItem("sign_language_model", jsonStr);
    
    logMsg("💾 Brain successfully saved to browser!");
    updateTrainingCount();
}

function loadModel() {
    let jsonStr = localStorage.getItem("sign_language_model");
    if (jsonStr) {
        try {
            let datasetObj = JSON.parse(jsonStr);
            let tensorObj = {};
            Object.keys(datasetObj).forEach((key) => {
                // Reconstruct the 2D tensor (samples x 63 flattened points)
                tensorObj[key] = tf.tensor2d(datasetObj[key], [datasetObj[key].length / 63, 63]);
            });
            classifier.setClassifierDataset(tensorObj);
            logMsg("✅ Saved brain loaded from local storage!");
            updateTrainingCount();
        } catch (e) {
            logMsg("❌ Error parsing saved brain. Starting fresh.");
        }
    }
}

function updateTrainingCount() {
    if(!classifier) return;
    let total = 0;
    const classExampleCount = classifier.getClassExampleCount();
    Object.keys(classExampleCount).forEach(key => total += classExampleCount[key]);
    trainingCountText.textContent = `Images in Brain: ${total}`;
}

// Training UI Event Listeners
trainBtn.addEventListener('mousedown', () => { isTraining = true; });
trainBtn.addEventListener('mouseup', () => { isTraining = false; updateTrainingCount(); });
trainBtn.addEventListener('mouseleave', () => { isTraining = false; updateTrainingCount(); });

saveModelBtn.addEventListener('click', saveModel);
clearModelBtn.addEventListener('click', () => {
    classifier.clearAllClasses();
    localStorage.removeItem("sign_language_model");
    updateTrainingCount();
    logMsg("🗑️ Brain erased. AI forgot everything.");
});


// ---------------------------------------------------------
// 1. Digital Twin Avatar (Three.js Setup)
// ---------------------------------------------------------
const avatarContainer = document.getElementById('avatar-container');
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, avatarContainer.clientWidth / 300, 0.1, 100);
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });

renderer.setSize(avatarContainer.clientWidth, 300);
avatarContainer.appendChild(renderer.domElement);

// Add lighting
const ambientLight = new THREE.AmbientLight(0xffffff, 0.6);
scene.add(ambientLight);
const dirLight = new THREE.DirectionalLight(0xffffff, 0.8);
dirLight.position.set(0, 5, 5);
scene.add(dirLight);

// Create a simple "Head" and "Mouth" for the Digital Twin
const headGeometry = new THREE.SphereGeometry(1.5, 32, 32);
const headMaterial = new THREE.MeshPhongMaterial({ color: 0xffccaa });
const head = new THREE.Mesh(headGeometry, headMaterial);
scene.add(head);

// Eyes
const eyeGeometry = new THREE.SphereGeometry(0.2, 16, 16);
const eyeMaterial = new THREE.MeshBasicMaterial({ color: 0x111111 });
const leftEye = new THREE.Mesh(eyeGeometry, eyeMaterial);
leftEye.position.set(-0.6, 0.5, 1.3);
head.add(leftEye);
const rightEye = new THREE.Mesh(eyeGeometry, eyeMaterial);
rightEye.position.set(0.6, 0.5, 1.3);
head.add(rightEye);

// Mouth (We will animate this based on speaking and expressions)
const mouthGeometry = new THREE.BoxGeometry(1, 0.1, 0.2);
const mouthMaterial = new THREE.MeshBasicMaterial({ color: 0x882222 });
const mouth = new THREE.Mesh(mouthGeometry, mouthMaterial);
mouth.position.set(0, -0.5, 1.4);
head.add(mouth);

camera.position.z = 5;

let isSpeaking = false;
let mouthScaleState = 0;

// Animation Loop for Avatar
function animateAvatar() {
    requestAnimationFrame(animateAvatar);
    
    // Slight idle bobbing
    head.rotation.y = Math.sin(Date.now() * 0.001) * 0.1;
    head.position.y = Math.sin(Date.now() * 0.002) * 0.05;

    // Apply facial expression to Avatar
    if (currentExpression === "Happy" || currentExpression === "Laughing") {
        mouth.scale.set(1.5, mouth.scale.y, 1);
        mouth.position.y = -0.4;
    } else if (currentExpression === "Sad" || currentExpression === "Crying") {
        mouth.scale.set(0.8, mouth.scale.y, 1);
        mouth.position.y = -0.6;
    } else if (currentExpression === "Angry") {
        mouth.scale.set(0.6, mouth.scale.y, 1);
        mouth.position.y = -0.5;
    } else if (currentExpression === "Sleepy" || currentExpression === "Tired") {
        mouth.scale.set(1, 0.5, 1);
        leftEye.scale.set(1, 0.3, 1);
        rightEye.scale.set(1, 0.3, 1);
    } else {
        mouth.scale.set(1, mouth.scale.y, 1);
        mouth.position.y = -0.5;
        leftEye.scale.set(1, 1, 1);
        rightEye.scale.set(1, 1, 1);
    }

    // Mouth animation for speaking
    if (isSpeaking || currentExpression === "Laughing") {
        mouthScaleState += 0.2;
        mouth.scale.y = 1 + Math.abs(Math.sin(mouthScaleState)) * 5; // Animate mouth opening
    } else if (currentExpression !== "Sleepy" && currentExpression !== "Tired") {
        mouth.scale.y = 1; // Closed mouth
    }
    
    renderer.render(scene, camera);
}
animateAvatar();

// Resize handling
window.addEventListener('resize', () => {
    if(avatarContainer.clientWidth > 0) {
        camera.aspect = avatarContainer.clientWidth / 300;
        camera.updateProjectionMatrix();
        renderer.setSize(avatarContainer.clientWidth, 300);
    }
});

// ---------------------------------------------------------
// 2. Text-To-Speech Output
// ---------------------------------------------------------
function speakTranslation(text) {
    if ('speechSynthesis' in window) {
        const utterance = new SpeechSynthesisUtterance(text);
        utterance.onstart = () => { isSpeaking = true; };
        utterance.onend = () => { isSpeaking = false; mouthScaleState = 0; };
        window.speechSynthesis.speak(utterance);
        logMsg(`Spoke: "${text}"`);
    } else {
        logMsg("Text-to-Speech not supported in this browser.");
    }
}

// ---------------------------------------------------------
// 3. MediaPipe Sign/Gesture Recognition (Input)
// ---------------------------------------------------------
function getDistance(p1, p2) {
    return Math.sqrt(Math.pow(p1.x - p2.x, 2) + Math.pow(p1.y - p2.y, 2));
}

function analyzeFaceLandmarks(landmarks) {
    // Face Mesh Landmarks reference (simplified):
    // 13: Upper lip center, 14: Lower lip center
    // 61: Left mouth corner, 291: Right mouth corner
    // 159, 145: Left eye upper/lower. 386, 374: Right eye upper/lower
    // 105: Left upper brow. 334: Right upper brow
    
    const mouthOpen = getDistance(landmarks[13], landmarks[14]);
    const mouthWidth = getDistance(landmarks[61], landmarks[291]);
    const leftEyeOpen = getDistance(landmarks[159], landmarks[145]);
    const rightEyeOpen = getDistance(landmarks[386], landmarks[374]);
    const avgEyeOpen = (leftEyeOpen + rightEyeOpen) / 2.0;

    // Distances relative to face size (approximate using distance from nose tip 1 to forehead 10)
    const faceSize = getDistance(landmarks[1], landmarks[10]);
    
    const normMouthOpen = mouthOpen / faceSize;
    const normMouthWidth = mouthWidth / faceSize;
    const normEyeOpen = avgEyeOpen / faceSize;

    // Heuristics for expressions
    if (normEyeOpen < 0.05) {
        return "Sleepy";
    }
    if (normEyeOpen < 0.08 && normMouthOpen < 0.02) {
        return "Tired";
    }
    if (normMouthWidth > 0.45 && normMouthOpen > 0.1) {
        return "Laughing";
    }
    if (normMouthWidth > 0.4) {
        return "Happy";
    }
    if (normMouthOpen > 0.2 && normEyeOpen < 0.1) {
        return "Crying"; // Wide mouth opening, squinty eyes
    }
    // Very rough heuristic for sad (mouth corners lower than center)
    const mouthCenterY = (landmarks[13].y + landmarks[14].y) / 2;
    if (landmarks[61].y > mouthCenterY + 0.02 && landmarks[291].y > mouthCenterY + 0.02) {
        return "Sad";
    }
    // Angry: Inner brows down (e.g. 107, 336 close to eyes)
    const leftBrowToEye = getDistance(landmarks[107], landmarks[159]);
    const normBrow = leftBrowToEye / faceSize;
    if (normBrow < 0.1) {
        return "Angry";
    }

    return "Neutral";
}
// ==========================================
// 🧠 MEDIA-PIPE HOOKS INTO TFJS KNN CLASSIFIER
// ==========================================

// Helper function to extract and normalize Hand Landmarks into a 1D Array (Size: 63)
function extractLandmarkFeatures(landmarks) {
    // We normalize all coordinates relative to the wrist (landmark 0) 
    // so the gesture works regardless of where the hand is on screen.
    const wristX = landmarks[0].x;
    const wristY = landmarks[0].y;
    const wristZ = landmarks[0].z;

    let features = [];
    for (let i = 0; i < landmarks.length; i++) {
        features.push(landmarks[i].x - wristX);
        features.push(landmarks[i].y - wristY);
        features.push(landmarks[i].z - wristZ); // Z helps distinguish overlapping fingers like 'R'
    }
    return features;
}

function onResultsHands(results) {
    canvasCtx.save();
    canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);
    canvasCtx.drawImage(results.image, 0, 0, canvasElement.width, canvasElement.height);

    if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
        for (const landmarks of results.multiHandLandmarks) {
            drawConnectors(canvasCtx, landmarks, HAND_CONNECTIONS, {color: '#00FF00', lineWidth: 3});
            drawLandmarks(canvasCtx, landmarks, {color: '#FF0000', lineWidth: 1});
        }

        if (isTranslating) {
            // Flatten the first hand's landmarks into a 63-element array
            const features = extractLandmarkFeatures(results.multiHandLandmarks[0]);
            const tensor = tf.tensor2d([features]);

            // Optional: If two hands are detected (e.g. for Clapping), we could combine them 
            // into a 126-element array, but for "fast" execution we'll stick to dominant single hand + heuristics.

            if (isTraining) {
                // ADD TO CLASSIFIER
                const label = gestureSelector.value;
                classifier.addExample(tensor, label);
            } else {
                // PREDICT
                if (classifier.getNumClasses() > 0) {
                    classifier.predictClass(tensor).then(res => {
                        // Only accept if confidence is high and we aren't rapidly flipping
                        if (res.confidences[res.label] > 0.6) {
                            if (res.label !== lastHandTranslation) {
                                lastHandTranslation = res.label;
                                updateDashboard();
                            }
                        }
                    });
                }
            }
        }
    } else {
        lastHandTranslation = "";
    }
    canvasCtx.restore();
}

// Keep the Face Mesh for expressions, as Custom Gestures only does Hands
function onResultsFace(results) {
    if (results.multiFaceLandmarks && results.multiFaceLandmarks.length > 0) {
        for (const landmarks of results.multiFaceLandmarks) {
            if (isTranslating) {
                const expression = analyzeFaceLandmarks(landmarks);
                if (expression !== lastFaceTranslation) {
                    lastFaceTranslation = expression;
                    currentExpression = expression;
                    updateDashboard();
                }
            }
        }
    } else {
        lastFaceTranslation = "";
        currentExpression = "Neutral";
    }
}

function updateDashboard() {
    const now = Date.now();
    
    // Check cooldown for speech (don't spam TTS)
    const canSpeak = (now - lastTranslationTime > TRANSLATION_COOLDOWN);

    let combinedText = "";
    if (lastHandTranslation) combinedText += `${lastHandTranslation}. `;
    if (lastFaceTranslation && lastFaceTranslation !== "Neutral") combinedText += `${lastFaceTranslation}.`;
    
    if (combinedText.trim()) {
        translatedTextEl.textContent = combinedText;
        if (canSpeak) {
            speakTranslation(combinedText);
            lastTranslationTime = now;
        }
    } else {
        translatedTextEl.textContent = "Waiting for steady sign detection...";
    }
}

const cameraObj = new Camera(videoElement, {
    onFrame: async () => {
        if(isTranslating){
            // Pass the webcam frame straight into TFJS loop
            await hands.send({image: videoElement});
            await faceMesh.send({image: videoElement});
        }
    },
    width: 640,
    height: 480
});

// Retrieve MediaPipe Hands for passing into TFJS
const hands = new Hands({locateFile: (file) => {
    return `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`;
}});
hands.setOptions({
    maxNumHands: 2,
    modelComplexity: 1, 
    minDetectionConfidence: 0.6,
    minTrackingConfidence: 0.6
});
hands.onResults(onResultsHands);

// Only keep face mesh for facial expressions
const faceMesh = new FaceMesh({locateFile: (file) => {
    return `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/${file}`;
}});
faceMesh.setOptions({
    maxNumFaces: 1,
    refineLandmarks: true,
    minDetectionConfidence: 0.5,
    minTrackingConfidence: 0.5
});
faceMesh.onResults(onResultsFace);

startBtn.addEventListener('click', () => {
    if (!isModelLoaded) {
        alert("Wait! The TFJS Model has not loaded yet.");
        return;
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        alert("🚨 Webcam Access Blocked By Browser!\n\nTo use the webcam, you MUST load this site over a secure connection.\n\nPlease open this exact URL in your browser: https://localhost:8081\n\n(Click 'Advanced' -> 'Proceed' if you see an SSL warning).");
        logMsg("Failed to start webcam: Browser security blocked getUserMedia.");
        return;
    }

    isTranslating = true;
    cameraObj.start();
    
    statusText.textContent = "Status: Translating...";
    logMsg("System started.");
    startBtn.style.opacity = 0.5;
    stopBtn.style.opacity = 1;
});

stopBtn.addEventListener('click', () => {
    isTranslating = false;
    cameraObj.stop();
    statusText.textContent = "Status: Stopped.";
    logMsg("System stopped.");
    startBtn.style.opacity = 1;
    stopBtn.style.opacity = 0.5;
    
    // Clear canvas
    canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);
    translatedTextEl.textContent = "...";
    currentExpression = "Neutral";
    lastHandTranslation = "";
    lastFaceTranslation = "";
});

logMsg("App initialized. Waiting for task file to load...");
