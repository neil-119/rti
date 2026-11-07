import WebSocket from 'ws';

async function testSignaling() {
  console.log('Testing WebSocket signaling...');
  const room = 'test-room';
  
  // Connect Peer A (Runner)
  const peerA = new WebSocket('ws://127.0.0.1:8081/api/v1/signal/ws?room_id=' + room + '&peer_id=runner-1');
  
  // Connect Peer B (Web)
  const peerB = new WebSocket('ws://127.0.0.1:8081/api/v1/signal/ws?room_id=' + room + '&peer_id=web-1');

  let aReady = false, bReady = false;

  await new Promise(resolve => {
    peerA.on('open', () => { aReady = true; if(bReady) resolve(); });
    peerB.on('open', () => { bReady = true; if(aReady) resolve(); });
  });

  console.log('Both peers connected to signaling server');

  const bMessages = [];
  peerB.on('message', data => bMessages.push(JSON.parse(data.toString())));

  // Peer A sends an offer to Peer B
  const offer = { target_peer: 'web-1', type: 'offer', payload: 'SDP-OFFER-DATA' };
  peerA.send(JSON.stringify(offer));

  // Wait for B to receive it
  await new Promise(resolve => setTimeout(resolve, 500));

  if (bMessages.length > 0 && bMessages[0].type === 'offer' && bMessages[0].payload === 'SDP-OFFER-DATA') {
    console.log('PASS: Peer B received offer from Peer A');
  } else {
    console.error('FAIL: Peer B did not receive offer');
    process.exit(1);
  }

  peerA.close();
  peerB.close();
  console.log('WebRTC Signaling Test Passed!');
}

testSignaling().catch(console.error);
