const startButton = document.getElementById('startButton');
const stopButton = document.getElementById('stopButton');
const statusDiv = document.getElementById('status');
const audioPlayback = document.getElementById('audioPlayback');
const transcriptionDiv = document.getElementById('transcription');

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
            const audioBlob = new Blob(audioChunks, { type: 'audio/webm' }); // or 'audio/wav' if supported and preferred
            audioPlayback.src = URL.createObjectURL(audioBlob);
            audioChunks = []; // Reset for next recording

            statusDiv.textContent = 'Sending audio to server...';

            // Convert Blob to Base64 to send as string, as per backend expectation
            const reader = new FileReader();
            reader.readAsDataURL(audioBlob);
            reader.onloadend = async () => {
                const base64AudioData = reader.result; // This includes the "data:audio/webm;base64," prefix
                
                try {
                    const response = await fetch('/stt', { // Assuming server is running on the same origin
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({ audio_data: base64AudioData })
                    });

                    if (!response.ok) {
                        const errorData = await response.json();
                        throw new Error(`Server error: ${response.status} - ${errorData.detail || response.statusText}`);
                    }

                    const result = await response.json();
                    transcriptionDiv.textContent = result.text;
                    statusDiv.textContent = 'Transcription received.';
                } catch (error) {
                    console.error('Error sending audio or processing response:', error);
                    statusDiv.textContent = `Error: ${error.message}`;
                    transcriptionDiv.textContent = '';
                }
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