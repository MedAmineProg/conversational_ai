// --- DOM ELEMENT GETTERS (Declare all at the top) ---
console.log('Script.js loaded - version 1.8');
appendMessageToChatLog = appendMessageToChatLog || function(msg, type) { console.log(`[${type}] ${msg}`); };
const audioPlayback = document.getElementById('responseAudio');
const statusDiv = document.getElementById('responseText');
const audioFileInput = document.getElementById('audioFileInput');
const uploadButton = document.getElementById('uploadButton');
const scrollToTopBtn = document.getElementById('scrollToTopBtn');
const callAgentButton = document.getElementById('callAgentButton');
const hangupButton = document.getElementById('hangupButton');
const callStatusDiv = document.getElementById('callStatus');
const nameInput = document.getElementById('nameInput');
const chatLog = document.getElementById('log'); // Ensure this ID ('log' or 'chatLog') matches your HTML
const recordButton = document.getElementById('recordButton');
const stopButton = document.getElementById('stopButton');
const responseTextDiv = document.getElementById('responseText');
const responseAudio = document.getElementById('responseAudio');
// const startButton = document.getElementById('startButton'); // Uncomment if you use a startButton

// --- GLOBAL VARIABLES ---
let mediaRecorder;
let audioChunks = [];
let lastInputMethod = null; // Can be 'record', 'upload', or 'call'
let twilioDevice;
let activeConnection;
let webSocket; // If used for other purposes, otherwise can be removed if only for PCM
let audioContext; // For PCM player if you implement it
let pcmPlayer; // For PCM player if you implement it

// --- CORE FUNCTIONS ---

// Function to append messages to the chat log
function appendMessageToChatLog(message, sender) {
    const messageDiv = document.createElement('div');
    messageDiv.classList.add('message');

    const timestampSpan = document.createElement('span');
    timestampSpan.classList.add('timestamp');
    const now = new Date();
    timestampSpan.textContent = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

    const senderStrong = document.createElement('strong');

    if (sender === 'user') {
        messageDiv.classList.add('user-message');
        senderStrong.textContent = 'You: ';
    } else if (sender === 'agent') {
        messageDiv.classList.add('agent-message');
        senderStrong.textContent = 'Agent: ';
    } else {
        senderStrong.textContent = 'System: ';
    }

    messageDiv.appendChild(senderStrong);
    messageDiv.append(message);
    messageDiv.appendChild(timestampSpan);
    if (chatLog) {
        chatLog.appendChild(messageDiv);
        // chatLog.scrollTop = chatLog.scrollHeight; // Optional: if chatLog has its own scroll
    }
    window.scrollTo(0, document.body.scrollHeight); // Scroll main window
}

async function sendAudioDataToServer(audioData, fileName) {
    if (statusDiv) statusDiv.textContent = 'Sending audio to server...';
    appendMessageToChatLog("[Sending audio for transcription...]", 'user');
    const formData = new FormData();
    formData.append('audio_file', audioData, fileName || 'recording.webm');

    try {
        // 1. STT Call
        const sttResponseFetch = await fetch('/stt/', {
            method: 'POST',
            body: formData
        });
        if (!sttResponseFetch.ok) {
            const errorData = await sttResponseFetch.json().catch(() => ({ detail: sttResponseFetch.statusText }));
            throw new Error(`STT Error: ${sttResponseFetch.status} - ${errorData.detail || sttResponseFetch.statusText}`);
        }
        const sttResult = await sttResponseFetch.json();
        appendMessageToChatLog(`Transcribed: "${sttResult.transcribed_text}"`, 'user');
        if (statusDiv) statusDiv.textContent = 'Transcription received. Understanding intent...';

        // 2. NLU Call
        const nluResponseFetch = await fetch('/nlu/', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: sttResult.transcribed_text })
        });
        if (!nluResponseFetch.ok) {
            const errorData = await nluResponseFetch.json().catch(() => ({ detail: nluResponseFetch.statusText }));
            throw new Error(`NLU Error: ${nluResponseFetch.status} - ${errorData.detail || nluResponseFetch.statusText}`);
        }
        const nluResult = await nluResponseFetch.json();
        appendMessageToChatLog(`Intent: ${nluResult.intent}`, 'system');
        if (statusDiv) statusDiv.textContent = 'Intent understood. Generating reply...';

        // 3. Reply Call
        const replyResponseFetch = await fetch('/reply/', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                intent: nluResult.intent,
                entities: nluResult.entities,
                user_text: nluResult.text
            })
        });
        if (!replyResponseFetch.ok) {
            const errorData = await replyResponseFetch.json().catch(() => ({ detail: replyResponseFetch.statusText }));
            throw new Error(`Reply Error: ${replyResponseFetch.status} - ${errorData.detail || replyResponseFetch.statusText}`);
        }
        const replyResult = await replyResponseFetch.json();
        appendMessageToChatLog(replyResult.reply_text, 'agent');
        if (statusDiv) statusDiv.textContent = 'Reply received. Generating audio...';

        // 4. TTS Call
        const ttsResponseFetch = await fetch('/tts/', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: replyResult.reply_text })
        });
        if (!ttsResponseFetch.ok) {
            const errorData = await ttsResponseFetch.json().catch(() => ({ detail: ttsResponseFetch.statusText }));
            throw new Error(`TTS Error: ${ttsResponseFetch.status} - ${errorData.detail || ttsResponseFetch.statusText}`);
        }

        const ttsResult = await ttsResponseFetch.json();
        if (audioPlayback) {
            audioPlayback.src = `data:audio/wav;base64,${ttsResult.audio}`;
            audioPlayback.play();
        }
        if (statusDiv) statusDiv.textContent = 'Agent response playing.';

        if (audioPlayback) {
            audioPlayback.onended = () => {
                if (statusDiv) statusDiv.textContent = 'Agent finished. Ready for your next input.';
                if (lastInputMethod === 'record') {
                    if (recordButton && !recordButton.disabled) {
                        appendMessageToChatLog('[Auto-restarting recording...]', 'system');
                        recordButton.click();
                    }
                } else if (lastInputMethod === 'upload') {
                    appendMessageToChatLog('[Please select a new file to upload.]', 'system');
                    if (statusDiv) statusDiv.textContent = 'Please select a new audio file to continue.';
                    if (audioFileInput) audioFileInput.value = '';
                    if (uploadButton) uploadButton.disabled = false;
                }
            };
        }

    } catch (error) {
        console.error('Error in processing chain:', error);
        if (statusDiv) statusDiv.textContent = `Error: ${error.message}`;
        appendMessageToChatLog(`Error: ${error.message}`, 'system');
        if (recordButton) recordButton.disabled = false;
        if (stopButton) stopButton.disabled = true;
        if (uploadButton) uploadButton.disabled = false;
    }
}

async function initializeTwilioDevice() {
    console.log('Starting Twilio Device initialization...');
    appendMessageToChatLog('[Initializing Twilio Device...]', 'system');
    if (callStatusDiv) callStatusDiv.textContent = 'Initializing...';
    
    // Check if Twilio SDK is loaded
    if (typeof Twilio === 'undefined') {
        const errorMsg = 'Twilio SDK not loaded';
        console.error(errorMsg);
        appendMessageToChatLog(`[Error: ${errorMsg}]`, 'system');
        if (callStatusDiv) callStatusDiv.textContent = `Error: ${errorMsg}`;
        return;
    }
    
    appendMessageToChatLog('[Twilio SDK loaded successfully]', 'system');
    
    try {
        console.log('Fetching Twilio token...');
        appendMessageToChatLog('[Fetching Twilio token...]', 'system');
        
        // Get user identity from input field
        const userIdentity = nameInput ? nameInput.value.trim() : '';
        const requestBody = userIdentity ? { identity: userIdentity } : {};
        
        const response = await fetch('/token', { 
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(requestBody)
        });
        if (!response.ok) {
            const errorData = await response.json().catch(() => ({ detail: response.statusText }));
            throw new Error(`Failed to get Twilio token: ${errorData.detail || response.statusText}`);
        }
        const data = await response.json();
        const token = data.token;
        console.log('Token received, creating Twilio Device...');
        appendMessageToChatLog('[Token received, creating device...]', 'system');

        twilioDevice = new Twilio.Device(token, {
            logLevel: 1,
        });
        console.log('Twilio Device created, setting up event handlers...');
        appendMessageToChatLog('[Device created, setting up handlers...]', 'system');

        twilioDevice.on("registered", function(device) {
            appendMessageToChatLog('[Twilio Device Registered and Ready]', 'system');
            if (callStatusDiv) callStatusDiv.textContent = 'Ready to call';
            if (callAgentButton) callAgentButton.disabled = false;
        });

        twilioDevice.on("error", function(error) {
            console.error("Twilio.Device Error: ", error);
            appendMessageToChatLog(`[Twilio Error: ${error.message}]`, 'system');
            if (callStatusDiv) callStatusDiv.textContent = `Error: ${error.message}`;
            if (callAgentButton) callAgentButton.disabled = true;
        });

        twilioDevice.on("connect", function(connection) {
            activeConnection = connection;
            const timestamp = new Date().toLocaleTimeString();
            appendMessageToChatLog(`[Call Started at ${timestamp}]`, 'system');
            updateCallStatus('Call Active - Connected');
            if (callAgentButton) callAgentButton.disabled = true;
            if (hangupButton) hangupButton.disabled = false;
            
            console.log('Call connected successfully');
        });

        twilioDevice.on("disconnect", function(connection) {
            activeConnection = null;
            const timestamp = new Date().toLocaleTimeString();
            appendMessageToChatLog(`[Call Ended at ${timestamp}]`, 'system');
            updateCallStatus('Call Ended - Ready for new call');
            if (callAgentButton) callAgentButton.disabled = false;
            if (hangupButton) hangupButton.disabled = true;
            
            // Log call duration if available
            if (connection && connection.status() === 'closed') {
                console.log('Call connection closed properly');
            }
        });

        console.log('Registering Twilio Device...');
        appendMessageToChatLog('[Registering device...]', 'system');
        twilioDevice.register();
        console.log('Twilio Device registration initiated');
        appendMessageToChatLog('[Registration call completed, waiting for registered event...]', 'system');
        
        // Add a timeout to detect if registered event never fires
        setTimeout(() => {
            if (callAgentButton && callAgentButton.disabled) {
                appendMessageToChatLog('[Warning: Device registered event not received after 10 seconds]', 'system');
            }
        }, 10000);

    } catch (error) {
        console.error('Error initializing Twilio Device:', error);
        appendMessageToChatLog(`[Error initializing Twilio: ${error.message}]`, 'system');
        if (callStatusDiv) callStatusDiv.textContent = `Initialization Error: ${error.message}`;
        if (callAgentButton) callAgentButton.disabled = true;
    }
}

// --- SCRIPT INITIALIZATION (DOM Ready) ---
document.addEventListener('DOMContentLoaded', () => {
    const callButton = document.getElementById('callButton');
    const hangupButton = document.getElementById('hangupButton');
    const callAgentButton = document.getElementById('callAgentButton'); // This might be an old reference or a different button
    const stopButton = document.getElementById('stopButton');
    const nameInput = document.getElementById('nameInput');

    if (callButton) {
        callButton.addEventListener('click', makeCall);
    }

    if (hangupButton) {
        hangupButton.addEventListener('click', hangupCall);
    }

    if (callAgentButton) {
        callAgentButton.addEventListener('click', makeCall);
    }

    if (uploadButton) {
        uploadButton.addEventListener('click', () => {
            const file = audioFileInput ? audioFileInput.files[0] : null;
            if (!file) {
                if (statusDiv) statusDiv.textContent = 'Please choose an audio file first.';
                return;
            }
            lastInputMethod = 'upload';
            uploadButton.disabled = true;
            sendAudioDataToServer(file, file.name);
        });
    }

    if (recordButton) {
        recordButton.addEventListener('click', startRecording);
    }

    if (stopButton) {
        stopButton.addEventListener('click', stopRecording);
    }

    // Initialize Twilio Device
    initializeTwilioDevice();

    // Initially disable buttons that should be enabled by other actions
    if (hangupButton) hangupButton.disabled = true;
    if (callAgentButton) callAgentButton.disabled = true; // Enabled once Twilio is ready
    if (stopButton) stopButton.disabled = true; // Enabled when recording starts
});

async function startRecording() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        mediaRecorder = new MediaRecorder(stream);
        audioChunks = [];

        mediaRecorder.ondataavailable = (event) => {
            audioChunks.push(event.data);
        };

        mediaRecorder.onstop = () => {
            stream.getTracks().forEach((track) => track.stop());
            const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
            lastInputMethod = 'record';
            sendAudioDataToServer(audioBlob, 'recording.webm');
        };

        mediaRecorder.start();
        if (statusDiv) statusDiv.textContent = 'Recording... click Stop when done.';
        appendMessageToChatLog('[Recording started]', 'system');
        if (recordButton) recordButton.disabled = true;
        if (stopButton) {
            stopButton.disabled = false;
            stopButton.style.display = '';
        }
    } catch (error) {
        console.error('Error accessing microphone:', error);
        if (statusDiv) statusDiv.textContent = `Microphone error: ${error.message}`;
    }
}

function stopRecording() {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        mediaRecorder.stop();
    }
    if (recordButton) recordButton.disabled = false;
    if (stopButton) {
        stopButton.disabled = true;
        stopButton.style.display = 'none';
    }
}

// Function to update the call status display on the page
function updateCallStatus(status) {
    const callStatusElement = document.getElementById('callStatus');
    if (callStatusElement) {
        callStatusElement.textContent = `Call Status: ${status}`;
    } else {
        console.error('callStatus element not found in the DOM');
    }
}

async function makeCall() {
    console.log('makeCall function initiated');
    updateCallStatus('Calling...');

    if (!twilioDevice) {
        appendMessageToChatLog('[Twilio Device not initialized yet. Please wait.]', 'system');
        updateCallStatus('Error: Twilio not ready');
        console.error('Twilio Device not available to make a call.');
        return;
    }

    // Pass the destination for the call to the TwiML endpoint
    // Using 'client:assistant' to connect to the call assistant
    const params = { To: 'client:assistant' }; // This tells the TwiML endpoint where to route the call

    try {
        appendMessageToChatLog('[Attempting to connect call...]', 'system');
        activeConnection = await twilioDevice.connect({ params }); // Use the global activeConnection
        // Event handlers in initializeTwilioDevice (e.g., "connect", "disconnect") will manage UI updates from here.
    } catch (error) {
        console.error('Error making call:', error);
        appendMessageToChatLog(`[Call Error: ${error.message}]`, 'system');
        updateCallStatus(`Call Error: ${error.message}`);
        if (callAgentButton) callAgentButton.disabled = false; // Re-enable call button on failure
        if (hangupButton) hangupButton.disabled = true;
    }
}

function hangupCall() {
    console.log('hangupCall function initiated');
    
    if (activeConnection) {
        try {
            appendMessageToChatLog('[Hanging up call...]', 'system');
            updateCallStatus('Hanging up...');
            activeConnection.disconnect();
            // The 'disconnect' event handler will update the UI
        } catch (error) {
            console.error('Error hanging up call:', error);
            appendMessageToChatLog(`[Hangup Error: ${error.message}]`, 'system');
            updateCallStatus(`Hangup Error: ${error.message}`);
        }
    } else {
        appendMessageToChatLog('[No active call to hang up]', 'system');
        updateCallStatus('No active call');
        console.log('No active connection to hang up');
    }
}