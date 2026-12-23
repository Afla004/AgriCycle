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

# Load model and class names
MODEL_PATH = os.path.join(settings.BASE_DIR, 'agricycle_model.keras')
CLASS_NAMES_PATH = os.path.join(settings.BASE_DIR, 'class_names.json')

model = tf.keras.models.load_model(MODEL_PATH)
with open(CLASS_NAMES_PATH, 'r') as f:
    CLASS_NAMES = json.load(f)

# Waste titles and Upcycle/Reuse ideas (English + Malayalam)
WASTE_INFO = {
    'coconut_husk': {
        'title': 'Coconut Husk (തെങ്ങിൻ തൊണ്ട്)',
        'uses': 'Coir fiber (ചകിരി), Cocopeat for gardening (ചകിരിച്ചോർ), Ropes & mats (കയർ ഉൽപ്പന്നങ്ങൾ), Organic manure (ജൈവവളം).',
        'is_compostable': True,
    },
    'banana_pseudostem': {
        'title': 'Banana Pseudostem (വാഴത്തട)',
        'uses': 'Banana fiber (വാഴനാര്), Eco-friendly paper (പേപ്പർ), Disposable plates (പ്ലേറ്റുകൾ), Handicrafts (കരകൗശല വസ്തുക്കൾ), Natural fertilizer (പ്രകൃതിദത്ത വളം).',
        'is_compostable': True,
    },
    'rice_straw': {
        'title': 'Rice Straw (വൈക്കോൽ)',
        'uses': 'Mushroom cultivation (കൂൺ കൃഷി), Cattle feed (കന്നുകാലി തീറ്റ), Biogas (ബയോഗ്യാസ്), Biodegradable plates (ബയോ-ഡിഗ്രേഡബിൾ പ്ലേറ്റുകൾ).',
        'is_compostable': True,
    },
    'sugarcane_bagasse': {
        'title': 'Sugarcane Bagasse (കരിമ്പിൻ ചണ്ടി)',
        'uses': 'Eco-friendly plates & cups (പരിസ്ഥിതി സൗഹൃദ പ്ലേറ്റുകളും കപ്പുകളും), Paper pulp (പേപ്പർ പൾപ്പ്), Biofuel (ബയോഫ്യൂവൽ).',
        'is_compostable': False,
    }
}

def home(request):
    context = {}
    if request.method == 'POST':
        # Step 1: Upload image and run AI classification
        if request.FILES.get('waste_image'):
            uploaded_file = request.FILES['waste_image']
            fs = FileSystemStorage()
            filename = fs.save(uploaded_file.name, uploaded_file)
            file_url = fs.url(filename)
            file_path = fs.path(filename)

            img = tf.keras.utils.load_img(file_path, target_size=(224, 224))
            img_array = tf.keras.utils.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)

            predictions = model.predict(img_array)
            predicted_index = np.argmax(predictions[0])
            predicted_class = CLASS_NAMES[predicted_index]
            confidence = round(float(np.max(predictions[0])) * 100, 2)

            info = WASTE_INFO.get(predicted_class, {
                'title': predicted_class,
                'uses': 'Can be reused or upcycled (റീയൂസ് / അപ്‌സൈക്കിൾ ചെയ്യാം).',
                'is_compostable': True
            })

            context = {
                'step': 'select_condition',
                'file_url': file_url,
                'predicted_class': predicted_class,
                'prediction': info['title'],
                'reuse_suggestions': info['uses'],
                'confidence': confidence,
            }

        # Step 2: Filter CSV data by selected condition and show recommendation
        elif request.POST.get('condition'):
            condition = request.POST.get('condition')
            predicted_class = request.POST.get('predicted_class')
            file_url = request.POST.get('file_url')
            confidence = request.POST.get('confidence')

            info = WASTE_INFO.get(predicted_class, {
                'title': predicted_class,
                'uses': 'Can be reused or upcycled (റീയൂസ് / അപ്‌സൈക്കിൾ ചെയ്യാം).',
                'is_compostable': True
            })

            sensor_data = None
            csv_path = os.path.join(settings.BASE_DIR, 'Compost Data.csv')

            try:
                with open(csv_path, mode='r', encoding='utf-8-sig') as file:
                    reader = list(csv.DictReader(file))
                    filtered_rows = []

                    for r in reader:
                        try:
                            d = int(float(r.get('Day', 0)))
                            if condition == 'fresh' and d <= 3:
                                filtered_rows.append(r)
                            elif condition == 'partial' and 4 <= d <= 10:
                                filtered_rows.append(r)
                            elif condition == 'old' and d > 10:
                                filtered_rows.append(r)
                        except ValueError:
                            continue

                    if filtered_rows:
                        row = random.choice(filtered_rows)
                        temp = float(row.get('Temperature', 0))
                        moisture = float(row.get('MC(%)', 0))
                        days = int(float(row.get('Day', 0)))
                        sensor_data = {'temp': temp, 'moisture': moisture, 'days': days}
                    else:
                        if condition == 'fresh':
                            sensor_data = {'temp': round(random.uniform(26.0, 30.0), 1), 'moisture': round(random.uniform(45.0, 60.0), 1), 'days': random.randint(1, 3)}
                        elif condition == 'partial':
                            sensor_data = {'temp': round(random.uniform(32.0, 42.0), 1), 'moisture': round(random.uniform(50.0, 65.0), 1), 'days': random.randint(4, 10)}
                        else:
                            sensor_data = {'temp': round(random.uniform(45.0, 58.0), 1), 'moisture': round(random.uniform(40.0, 55.0), 1), 'days': random.randint(11, 30)}
            except Exception as e:
                sensor_data = {
                    'temp': 28.0,
                    'moisture': 48.0,
                    'days': 2 if condition == 'fresh' else (7 if condition == 'partial' else 18)
                }

            # Condition-based recommendation (English + Malayalam)
            if condition == 'fresh':
                condition_label = "Fresh (ഫ്രഷ് - 0–3 Days)"
                recommendation = (
                    "Since this waste is fresh, it is best suited for Upcycling into new products. "
                    "(ഇത് നല്ല ഫ്രഷ് ആയതിനാൽ പുതിയ ഉൽപ്പന്നങ്ങൾ (Upcycle) ഉണ്ടാക്കാനാണ് ഏറ്റവും അനുയോജ്യം.)"
                )
            elif condition == 'partial':
                condition_label = "Partially Aged (കുറച്ച് പഴകിയത് - 4–10 Days)"
                recommendation = (
                    "This waste is partially aged. You can either Upcycle it or Compost it based on your preference. "
                    "(ഇത് അല്പം പഴകിയതാണ്. അതിനാൽ അപ്‌സൈക്കിൾ ചെയ്യാനും കമ്പോസ്റ്റ് ആക്കാനും സാധിക്കും. നിങ്ങളുടെ ഇഷ്ടം പോലെ തിരഞ്ഞെടുക്കാം.)"
                )
            else:
                condition_label = "Decaying / Old (അഴുകിയത് / പഴകിയത് - 11+ Days)"
                recommendation = (
                    "Since this waste is old/decaying, Composting is the best option. "
                    "(ഇത് കൂടുതൽ പഴകിയതും അഴുകിത്തുടങ്ങിയതുമായതിനാൽ ജൈവവളം (Compost) ആക്കാനാണ് ഏറ്റവും അനുയോജ്യം.)"
                )

            context = {
                'step': 'show_result',
                'file_url': file_url,
                'predicted_class': predicted_class,
                'prediction': info['title'],
                'reuse_suggestions': info['uses'],
                'confidence': confidence,
                'condition': condition,
                'condition_label': condition_label,
                'sensor_data': sensor_data,
                'recommendation': recommendation,
            }

    return render(request, 'core/home.html', context)

def compost_monitor(request):
    result = None
    initial_data = {
        'temp': request.GET.get('temp', ''),
        'moisture': request.GET.get('moisture', ''),
        'days': request.GET.get('days', ''),
    }

    if request.method == 'POST':
        try:
            temp = float(request.POST.get('temperature', 0))
            moisture = float(request.POST.get('moisture', 0))
            days = int(float(request.POST.get('days', 0)))
            initial_data = {'temp': temp, 'moisture': moisture, 'days': days}

            # Rule-based compost evaluation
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

    return render(request, 'core/compost.html', {'result': result, 'initial_data': initial_data})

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