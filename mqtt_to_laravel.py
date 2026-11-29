import json
import time
import threading
import requests
import paho.mqtt.client as mqtt

# === KONFIGURASI (Sesuaikan dengan setting di ESP32 & Laravel) ===
MQTT_BROKER = "broker.emqx.io"          # Ganti ke "127.0.0.1" jika pakai Mosquitto lokal
MQTT_PORT   = 1883
LARAVEL_URL = "http://127.0.0.1:8000"   # Alamat Laravel lokal

TOPIC_TRIGGER = "parkin/trigger"
TOPIC_RESET   = "parkin/reset"

last_izin = {"gate_masuk": "", "gate_keluar": ""}

def on_connect(client, userdata, flags, reason_code, properties):
    print(f"[MQTT] Tersambung ke {MQTT_BROKER} (rc={reason_code})")
    client.subscribe(TOPIC_TRIGGER)
    client.subscribe(TOPIC_RESET)

def on_message(client, userdata, msg):
    topic = msg.topic
    payload_str = msg.payload.decode("utf-8", errors="ignore")
    print(f"[MQTT -> LARAVEL] {topic} | {payload_str}")

    try:
        data = json.loads(payload_str)
    except json.JSONDecodeError:
        return

    gate = data.get("gate", "")

    if topic == TOPIC_TRIGGER:
        try:
            r = requests.post(f"{LARAVEL_URL}/api/parking/trigger", json=data, timeout=5)
            print(f"[LARAVEL] Trigger {gate} -> HTTP {r.status_code}")
        except Exception as e:
            print(f"[ERROR] Gagal kirim trigger ke Laravel: {e}")

    elif topic == TOPIC_RESET:
        last_izin[gate] = ""
        try:
            r = requests.post(f"{LARAVEL_URL}/api/parking/reset", json=data, timeout=5)
            print(f"[LARAVEL] Reset {gate} -> HTTP {r.status_code}")
        except Exception as e:
            print(f"[ERROR] Gagal kirim reset ke Laravel: {e}")

def pantau_perintah_laravel(client):
    """Mengecek perintah BUKA/TOLAK/BUZZER dari Laravel lalu meneruskannya ke ESP32 via MQTT."""
    while True:
        for gate in ("gate_masuk", "gate_keluar"):
            try:
                r = requests.get(f"{LARAVEL_URL}/api/parking/command?gate={gate}", timeout=3)
                if r.status_code != 200:
                    continue

                data = r.json().get("data") or {}
                izin = data.get("izin") or ""
                buzzer = bool(data.get("buzzer", False))

                kirim = {}
                if izin in ("BUKA", "TOLAK") and izin != last_izin[gate]:
                    kirim["izin"] = izin
                    last_izin[gate] = izin
                elif izin == "":
                    last_izin[gate] = ""

                if buzzer:
                    kirim["buzzer"] = True

                if kirim:
                    topic_cmd = f"parkin/command/{gate}"
                    client.publish(topic_cmd, json.dumps(kirim))
                    print(f"[LARAVEL -> MQTT] {topic_cmd} | {kirim}")

            except Exception as e:
                print(f"[WARN] Gagal baca command {gate}: {e}")

        time.sleep(0.7)

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = on_connect
client.on_message = on_message

client.connect(MQTT_BROKER, MQTT_PORT, 60)

# Jalankan pemantau Laravel di thread terpisah
threading.Thread(target=pantau_perintah_laravel, args=(client,), daemon=True).start()

print("=== MQTT-to-Laravel Bridge Aktif ===")
client.loop_forever()