import os
import json
import numpy as np
import random
import csv
import tensorflow as tf
from django.shortcuts import render
from django.conf import settings
from django.http import JsonResponse
from django.core.files.storage import FileSystemStorage

# മോഡലും ക്ലാസ് പേരുകളും ലോഡ് ചെയ്യുന്നു
MODEL_PATH = os.path.join(settings.BASE_DIR, 'agricycle_model.keras')
CLASS_NAMES_PATH = os.path.join(settings.BASE_DIR, 'class_names.json')

model = tf.keras.models.load_model(MODEL_PATH)
with open(CLASS_NAMES_PATH, 'r') as f:
    CLASS_NAMES = json.load(f)

# വായിക്കാൻ ഭംഗിയുള്ള പേരുകളും വിവരണങ്ങളും
WASTE_INFO = {
    'coconut_husk': {
        'title': 'Coconut Husk (തെങ്ങിൻ തൊണ്ട്)',
        'uses': 'ചകിരി, കൊക്കോപീറ്റ് (Cocopeat), കയർ ഉൽപ്പന്നങ്ങൾ, ജൈവവളം എന്നിവ ഉണ്ടാക്കാൻ ഉപയോഗിക്കാം.',
        'is_compostable': True,
    },
    'banana_pseudostem': {
        'title': 'Banana Pseudostem (വാഴത്തട)',
        'uses': 'വാഴനാര് (Banana fiber), പേപ്പർ, പ്രകൃതിദത്ത വളം, കരകൗശല വസ്തുക്കൾ എന്നിവയ്ക്കായി ഉപയോഗിക്കാം.',
        'is_compostable': True,
    },
    'rice_straw': {
        'title': 'Rice Straw (വൈക്കോൽ)',
        'uses': 'കൂൺ കൃഷി, കന്നുകാലി തീറ്റ, ബയോഗ്യാസ്, ബയോ-ഡിഗ്രേഡബിൾ പ്ലേറ്റുകൾ എന്നിവ ഉണ്ടാക്കാം.',
        'is_compostable': True,
    },
    'sugarcane_bagasse': {
        'title': 'Sugarcane Bagasse (കരിമ്പിൻ ചണ്ടി)',
        'uses': 'പരിസ്ഥിതി സൗഹൃദ പ്ലേറ്റുകളും കപ്പുകളും, പേപ്പർ പൾപ്പ്, ബയോഫ്യൂവൽ (Biofuel) എന്നിവയ്ക്കായി ഉപയോഗിക്കാം.',
        'is_compostable': False,
    }
}

def home(request):
    context = {}
    if request.method == 'POST' and request.FILES.get('waste_image'):
        uploaded_file = request.FILES['waste_image']
        fs = FileSystemStorage()
        filename = fs.save(uploaded_file.name, uploaded_file)
        file_url = fs.url(filename)
        file_path = fs.path(filename)

        # ചിത്രം 224x224 സൈസിലാക്കുന്നു (മോഡലിന്റെ ഉള്ളിൽ തന്നെ preprocess_input ഉള്ളതിനാൽ ഇവിടെ വീണ്ടും ചെയ്യുന്നില്ല)
        img = tf.keras.utils.load_img(file_path, target_size=(224, 224))
        img_array = tf.keras.utils.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)

        # പ്രെഡിക്ഷൻ നടത്തുന്നു
        predictions = model.predict(img_array)
        predicted_index = np.argmax(predictions[0])
        predicted_class = CLASS_NAMES[predicted_index]
        confidence = round(float(np.max(predictions[0])) * 100, 2)

        info = WASTE_INFO.get(predicted_class, {
            'title': predicted_class,
            'uses': 'ഇത് റീയൂസ് അല്ലെങ്കിൽ അപ്‌സൈക്കിൾ ചെയ്യാൻ സാധിക്കുന്നതാണ്.',
            'is_compostable': False
        })

        context = {
            'file_url': file_url,
            'prediction': info['title'],
            'reuse_suggestions': info['uses'],
            'is_compostable': info['is_compostable'],
            'confidence': confidence,
        }

    return render(request, 'core/home.html', context)

def compost_monitor(request):
    result = None
    if request.method == 'POST':
        try:
            temp = float(request.POST.get('temperature', 0))
            moisture = float(request.POST.get('moisture', 0))
            days = int(float(request.POST.get('days', 0)))

            # റൂൾ-ബേസ്ഡ് കമ്പോസ്റ്റ് വിലയിരുത്തൽ
            if days < 10 and 20 <= temp <= 40:
                stage = "Mesophilic Phase (തുടക്ക ഘട്ടം)"
                status = "Not Mature (ആരംഭ ഘട്ടം)"
                badge_class = "bg-info"
                advice = "സൂക്ഷ്മാണുക്കൾ പ്രവർത്തിച്ചു തുടങ്ങുന്ന ഘട്ടമാണ്. ഈർപ്പം 50–60% നിലനിർത്തുക."
            elif 45 <= temp <= 65:
                stage = "Thermophilic Phase (ചൂട് കൂടുന്ന ഘട്ടം)"
                status = "Active Composting (സജീവ ഘട്ടം)"
                badge_class = "bg-warning text-dark"
                advice = "അണുക്കളും കളവിത്തുകളും നശിക്കുന്ന പ്രധാന ഘട്ടം. വായുസഞ്ചാരം ഉറപ്പാക്കാൻ ഇടയ്ക്ക് ഇളക്കി കൊടുക്കുക."
            elif 25 <= temp <= 35 and 40 <= moisture <= 55 and days >= 30:
                stage = "Curing / Mature Phase (പാകമായ ഘട്ടം)"
                status = "Ready to Use! (വളം ഉപയോഗിക്കാൻ തയ്യാറാണ്)"
                badge_class = "bg-success"
                advice = "കമ്പോസ്റ്റ് പൂർണ്ണമായും പാകമായി. ഇത് നേരിട്ട് കൃഷിക്ക് ജൈവവളമായി ഉപയോഗിക്കാം."
            else:
                stage = "Cooling / Transition Phase (തണുക്കുന്ന ഘട്ടം)"
                status = "In Progress (പാകമായിക്കൊണ്ടിരിക്കുന്നു)"
                badge_class = "bg-secondary"
                advice = "താപനിലയും ഈർപ്പവും ശ്രദ്ധിക്കുക. വരണ്ടുപോയെങ്കിൽ അല്പം വെള്ളം തളിക്കുക, ഈർപ്പം കൂടുതലെങ്കിൽ ഉണങ്ങിയ ഇലകൾ/വൈക്കോൽ ചേർക്കുക."

            result = {
                'temp': temp,
                'moisture': moisture,
                'days': days,
                'stage': stage,
                'status': status,
                'badge_class': badge_class,
                'advice': advice,
            }
        except ValueError:
            pass

    return render(request, 'core/compost.html', {'result': result})

def get_real_sensor_data(request):
    csv_path = os.path.join(settings.BASE_DIR, 'Compost Data.csv')
    
    try:
        with open(csv_path, mode='r', encoding='utf-8-sig') as file:
            reader = list(csv.DictReader(file))
            row = random.choice(reader)
            
            return JsonResponse({
                't': row.get('Temperature', '').strip(),
                'm': row.get('MC(%)', '').strip(),
                'd': row.get('Day', '').strip(),
            })
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)