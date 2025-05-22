const startButton = document.getElementById('startButton');
const stopButton = document.getElementById('stopButton');
const statusDiv = document.getElementById('status');
const audioPlayback = document.getElementById('audioPlayback');
const transcriptionDiv = document.getElementById('transcription');
const audioFileInput = document.getElementById('audioFileInput');
const agentResponseDiv = document.createElement('div'); // Create a new div for agent's text response
agentResponseDiv.id = 'agentResponse';
agentResponseDiv.style.marginTop = '15px';
agentResponseDiv.style.padding = '10px';
agentResponseDiv.style.border = '1px solid #4CAF50'; // Green border for agent response
agentResponseDiv.style.minHeight = '50px';
agentResponseDiv.style.width = '80%';
agentResponseDiv.style.maxWidth = '500px';

// Insert the agent response div after the transcription div
transcriptionDiv.parentNode.insertBefore(agentResponseDiv, transcriptionDiv.nextSibling);

// Add a heading for the agent's response
const agentResponseHeading = document.createElement('h2');
agentResponseHeading.textContent = "Agent's Response:";
agentResponseDiv.parentNode.insertBefore(agentResponseHeading, agentResponseDiv);

let mediaRecorder;
let audioChunks = [];

startButton.onclick = async () => {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        mediaRecorder = new MediaRecorder(stream);

        mediaRecorder.ondataavailable = event => {
            audioChunks.push(event.data);
        };

        mediaRecorder.onstop = async () => {
            const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
            audioPlayback.src = URL.createObjectURL(audioBlob);
            audioChunks = [];

            const reader = new FileReader();
            reader.readAsDataURL(audioBlob);
            reader.onloadend = async () => {
                const base64AudioData = reader.result;
                await sendAudioDataToServer(base64AudioData); // Use the new function
            };
        };

        mediaRecorder.start();
        startButton.disabled = true;
        stopButton.disabled = false;
        statusDiv.textContent = 'Recording...';
        transcriptionDiv.textContent = ''; // Clear previous transcription
    } catch (error) {
        console.error('Error accessing microphone:', error);
        statusDiv.textContent = 'Error accessing microphone: ' + error.message;
    }
};

stopButton.onclick = () => {
    if (mediaRecorder && mediaRecorder.state === 'recording') {
        mediaRecorder.stop();
        startButton.disabled = false;
        stopButton.disabled = true;
        statusDiv.textContent = 'Recording stopped. Processing...';
    }
};

// Add event listener for the file input
audioFileInput.onchange = event => {
    const file = event.target.files[0];
    if (file) {
        const reader = new FileReader();
        reader.readAsDataURL(file); // Read file as base64 data URI
        reader.onloadend = async () => {
            const base64AudioData = reader.result;
            // You can optionally display the selected audio in the <audio> tag
            // audioPlayback.src = base64AudioData;
            await sendAudioDataToServer(base64AudioData); // Send it to the server
        };
        reader.onerror = (error) => {
            console.error('Error reading file:', error);
            statusDiv.textContent = 'Error reading file.';
            transcriptionDiv.textContent = '';
        };
        // Clear the file input value to allow selecting the same file again if needed
        event.target.value = null;
    } else {
        statusDiv.textContent = 'No file selected.';
    }
};

// Function to send audio data (either recorded or from file) to the backend
async function sendAudioDataToServer(base64AudioData) {
    statusDiv.textContent = 'Sending audio to server...';
    transcriptionDiv.textContent = ''; // Clear previous transcription
    agentResponseDiv.textContent = ''; // Clear previous agent response
    try {
        // 1. STT Call (already exists)
        statusDiv.textContent = 'Transcribing your audio...';
        const sttResponse = await fetch('http://127.0.0.1:8000/stt/', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ audio_data: base64AudioData })
        });

        if (!sttResponse.ok) {
            const errorData = await sttResponse.json().catch(() => ({ detail: sttResponse.statusText }));
            throw new Error(`STT Error: ${sttResponse.status} - ${errorData.detail || sttResponse.statusText}`);
        }
        const sttResult = await sttResponse.json();
        transcriptionDiv.textContent = sttResult.transcribed_text;
        statusDiv.textContent = 'Transcription received. Understanding intent...';

        // 2. NLU Call
        const nluResponse = await fetch('http://127.0.0.1:8000/nlu/', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: sttResult.transcribed_text })
        });

        if (!nluResponse.ok) {
            const errorData = await nluResponse.json().catch(() => ({ detail: nluResponse.statusText }));
            throw new Error(`NLU Error: ${nluResponse.status} - ${errorData.detail || nluResponse.statusText}`);
        }
        const nluResult = await nluResponse.json();
        statusDiv.textContent = 'Intent understood. Generating reply...';

        // 3. Reply Call
        const replyResponse = await fetch('http://127.0.0.1:8000/reply/', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                intent: nluResult.intent,
                entities: nluResult.entities,
                user_text: nluResult.text // Changed 'text' to 'user_text'
            })
        });

        if (!replyResponse.ok) {
            const errorData = await replyResponse.json().catch(() => ({ detail: replyResponse.statusText }));
            throw new Error(`Reply Error: ${replyResponse.status} - ${errorData.detail || replyResponse.statusText}`);
        }
        const replyResult = await replyResponse.json();
        agentResponseDiv.textContent = replyResult.reply_text; // Display agent's text response
        statusDiv.textContent = 'Reply received. Generating audio...';

        // 4. TTS Call
        const ttsResponse = await fetch('http://127.0.0.1:8000/tts/', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: replyResult.reply_text })
        });

        if (!ttsResponse.ok) {
            const errorData = await ttsResponse.json().catch(() => ({ detail: ttsResponse.statusText })); // TTS might not return JSON on error, but good practice
            throw new Error(`TTS Error: ${ttsResponse.status} - ${errorData.detail || ttsResponse.statusText}`);
        }
        
        // The TTS endpoint returns an audio file directly (e.g., audio/wav)
        const ttsAudioBlob = await ttsResponse.blob();
        const ttsAudioUrl = URL.createObjectURL(ttsAudioBlob);
        audioPlayback.src = ttsAudioUrl; // Set the audio source to the agent's spoken response
        audioPlayback.play(); // Automatically play the agent's response
        statusDiv.textContent = 'Agent response playing.';

    } catch (error) {
        console.error('Error in processing chain:', error);
        statusDiv.textContent = `Error: ${error.message}`;
        transcriptionDiv.textContent = transcriptionDiv.textContent || '(Transcription may have succeeded)'; // Keep transcription if it was successful before error
        agentResponseDiv.textContent = ''; // Clear agent response on error
    }
}