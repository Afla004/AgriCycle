from .models import WasteListing, WasteEnquiry
import csv
import os
import io
import qrcode
from django.http import HttpResponse
from django.shortcuts import get_object_or_404
from django.urls import reverse
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import numpy as np
from django.conf import settings
from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.core.files.storage import FileSystemStorage
from django.shortcuts import redirect, render

from .models import (
    CompostBatch,
    CompostCheck,
    CompostObservation,
    UserProfile,
    WasteAnalysis,
)

# ==========================================
# LOAD AI MODEL (agricycle_model.keras)
# ==========================================
CLASS_NAMES = [
    'banana_pseudostem',
    'coconut_husk',
    'rice_straw',
    'sugarcane_bagasse',
]

_model = None


def get_ai_model():
    global _model
    if _model is None:
        from tensorflow.keras.models import load_model

        possible_paths = [
            os.path.join(settings.BASE_DIR, 'agricycle_model.keras'),
            os.path.join(settings.BASE_DIR, 'core', 'agricycle_model.keras'),
            os.path.join(settings.BASE_DIR, 'models', 'agricycle_model.keras'),
        ]
        for path in possible_paths:
            if os.path.exists(path):
                _model = load_model(path)
                break
        if _model is None:
            raise FileNotFoundError(
                'agricycle_model.keras not found in project folder! Please check its location.'
            )
    return _model


def predict_waste(image_path):
    from tensorflow.keras.preprocessing import image

    model = get_ai_model()
    img = image.load_img(image_path, target_size=(224, 224))
    img_array = image.img_to_array(img)

    # Test-Time Augmentation (Original + Horizontal Flip)
    img_orig = np.expand_dims(img_array, axis=0)
    img_flip = np.expand_dims(np.fliplr(img_array), axis=0)

    pred_orig = model.predict(img_orig, verbose=0)[0]
    pred_flip = model.predict(img_flip, verbose=0)[0]

    avg_pred = (pred_orig + pred_flip) / 2.0
    print("TTA PREDICTIONS:", avg_pred)

    idx = int(np.argmax(avg_pred))
    predicted_class = CLASS_NAMES[idx]
    confidence = round(float(np.max(avg_pred)) * 100, 1)
    return predicted_class, confidence


# ==========================================
# HOME PAGE (ലോഗിൻ ചെയ്തവർക്ക് മാത്രം)
# ==========================================
@login_required(login_url='login')
def home(request):
    if not request.user.is_superuser and hasattr(request.user, 'profile') and request.user.profile.role == 'buyer':
        return redirect('waste_exchange')
    context = {}

    if request.method == 'POST':
        uploaded_file = request.FILES.get('waste_image') or request.FILES.get('image')
        predicted_class = request.POST.get('predicted_class')
        confidence = request.POST.get('confidence')
        file_url = request.POST.get('file_url') or request.POST.get('image_url')
        condition = request.POST.get('condition')

        # Step 1: Image Upload & AI Prediction
        if uploaded_file:
            fs = FileSystemStorage()
            filename = fs.save(uploaded_file.name, uploaded_file)
            file_url = fs.url(filename)
            full_image_path = fs.path(filename)

            try:
                predicted_class, confidence = predict_waste(full_image_path)
                if confidence < 75.0:
                    messages.warning(
                        request,
                        'AI confidence is low. Please verify the image or upload a clearer photo. '
                        '(കൃത്യത കുറവാണ്. ദയവായി കൂടുതൽ വ്യക്തമായ ഫോട്ടോ അപ്‌ലോഡ് ചെയ്യുക.)',
                    )
            except Exception as e:
                messages.error(request, f'AI Prediction error: {e}')
                predicted_class = None
                confidence = None

        context['predicted_class'] = predicted_class
        context['confidence'] = confidence
        context['file_url'] = file_url
        context['image_url'] = file_url
        context['condition'] = condition

        # Step 2: Age / Condition Selection
        if condition and predicted_class:
            if condition == 'fresh':
                days = 2
                condition_label = 'Fresh (ഫ്രഷ് - 0–3 Days)'
                recommendation = (
                    'This waste is fresh. Best suited for Upcycling / Reuse / Fibre Recovery. '
                    '(ഇത് പുതിയ മാലിന്യമാണ്. അപ്‌സൈക്ലിംഗിനും റീയൂസിനും ഏറ്റവും അനുയോജ്യം.)'
                )
            elif condition == 'partial':
                days = 9
                condition_label = 'Partially Aged (കുറച്ച് പഴകിയത് - 4–10 Days)'
                recommendation = (
                    'This waste is partially aged. You can either Upcycle it or Compost it based on your preference. '
                    '(ഇത് അല്പം പഴകിയതാണ്. അപ്‌സൈക്കിൾ ചെയ്യാനും കമ്പോസ്റ്റ് ആക്കാനും സാധിക്കും.)'
                )
            else:
                days = 15
                condition_label = 'Decaying / Old (അഴുകിയത് / പഴകിയത് - 11+ Days)'
                recommendation = (
                    'This waste is decaying. Composting is strongly recommended. '
                    '(ഇത് അഴുകിത്തുടങ്ങിയതാണ്. കമ്പോസ്റ്റ് ആക്കുന്നതാണ് ഏറ്റവും നല്ലത്.)'
                )

            temp, moisture = 35.0, 50.0
            csv_path = os.path.join(settings.BASE_DIR, 'Compost Data.csv')
            if os.path.exists(csv_path):
                with open(csv_path, mode='r', encoding='utf-8-sig') as file:
                    reader = list(csv.DictReader(file))
                    filtered = [r for r in reader if str(r.get('Day', '')).strip() == str(days)]
                    if filtered:
                        row = filtered[0]
                        temp = round(float(row.get('Temperature', temp)), 2)
                        moisture = round(float(row.get('MC(%)', moisture)), 2)

            context['sensor_data'] = {'temp': temp, 'moisture': moisture, 'days': days}
            context['recommendation'] = recommendation

            WasteAnalysis.objects.create(
                user=request.user,
                waste_type=predicted_class,
                confidence=float(confidence or 0.0),
                condition=condition_label,
                temperature=temp,
                moisture=moisture,
                days=days,
                recommendation=recommendation,
                image_url=file_url or '',
            )

    return render(request, 'core/home.html', context)


# ==========================================
# AUTHENTICATION & PROFILE
# ==========================================
def register_view(request):
    if request.user.is_authenticated:
        return redirect('home')

    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        email = request.POST.get('email', '').strip()
        password = request.POST.get('password', '')
        confirm_password = request.POST.get('confirm_password', '')
        role = request.POST.get('role', 'farmer')
        phone = request.POST.get('phone', '').strip()
        location = request.POST.get('location', '').strip()

        if password != confirm_password:
            messages.error(request, 'Passwords do not match! (പാസ്‌വേഡുകൾ പൊരുത്തപ്പെടുന്നില്ല!)')
            return render(request, 'core/register.html')

        if User.objects.filter(username=username).exists():
            messages.error(request, 'Username already taken! (ഈ യൂസർനെയിം നിലവിലുണ്ട്!)')
            return render(request, 'core/register.html')

        user = User.objects.create_user(username=username, email=email, password=password)
        UserProfile.objects.create(user=user, role=role, phone=phone, location=location)

        messages.success(
            request,
            'Account created successfully! Please login. (അക്കൗണ്ട് വിജയകരമായി നിർമ്മിച്ചു! ദയവായി ലോഗിൻ ചെയ്യുക.)',
        )
        return redirect('login')

    return render(request, 'core/register.html')


def login_view(request):
    if request.user.is_authenticated:
        return redirect('home')

    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        password = request.POST.get('password', '')

        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            role = user.profile.role if hasattr(user, 'profile') else 'farmer'
            if user.is_superuser or role == 'admin':
                return redirect('admin_dashboard')
            elif role == 'buyer':
                return redirect('waste_exchange')  # ബയർ നേരെ Waste Exchange-ലേക്ക്!
            return redirect('home')  # കർഷകൻ/യൂസർ നേരെ Home (AI Analyzer)-ലേക്ക്!
        else:
            messages.error(request, 'Invalid username or password! (യൂസർനെയിം അല്ലെങ്കിൽ പാസ്‌വേഡ് തെറ്റാണ്!)')

    return render(request, 'core/login.html')

def logout_view(request):
    logout(request)
    return redirect('login')


@login_required(login_url='login')
def profile_view(request):
    profile, _ = UserProfile.objects.get_or_create(user=request.user)

    if request.method == 'POST':
        request.user.email = request.POST.get('email', '').strip()
        request.user.first_name = request.POST.get('first_name', '').strip()
        request.user.save()

        profile.phone = request.POST.get('phone', '').strip()
        profile.location = request.POST.get('location', '').strip()
        profile.save()

        messages.success(request, 'Profile updated successfully! (പ്രൊഫൈൽ അപ്‌ഡേറ്റ് ചെയ്തു!)')
        return redirect('profile')

    return render(request, 'core/profile.html', {'profile': profile})

@login_required(login_url='login')
def admin_dashboard(request):
    is_admin = request.user.is_superuser or (hasattr(request.user, 'profile') and request.user.profile.role == 'admin')
    if not is_admin:
        messages.error(request, 'Access denied! Admins only. (അഡ്മിന് മാത്രമേ പ്രവേശനമുള്ളൂ!)')
        return redirect('home')

    # അഡ്മിനെ ഒഴിവാക്കി സാധാരണ യൂസർമാരെ മാത്രം എടുക്കുന്നു
    users = User.objects.filter(is_superuser=False, is_staff=False).order_by('-last_login')
    analyses = WasteAnalysis.objects.select_related('user').all().order_by('-created_at')
    batches = CompostBatch.objects.select_related('user').all().order_by('-id')
    exchange_listings = WasteListing.objects.select_related('seller').all().order_by('-created_at')

    user_overview = []
    for u in users:
        u_batches_count = sum(1 for b in batches if b.user_id == u.id)
        u_role = u.profile.role if hasattr(u, 'profile') else 'farmer'
        u_analyses_count = sum(1 for a in analyses if a.user_id == u.id)
        user_overview.append({
            'username': u.username,
            'role': u_role,
            'is_active': u.is_active,
            'is_composting': u_batches_count > 0,
            'batches_count': u_batches_count,
            'analyses_count': u_analyses_count,
            'last_login': u.last_login,
        })
       
    context = {
        'user_overview': user_overview,
        'total_users': users.count(),
        'active_users_count': users.filter(is_active=True).count(),
        'total_analyses': analyses.count(),
        'total_batches': batches.count(),
        'analyses': analyses,
        'batches': batches,
        'exchange_listings': exchange_listings,
    }
    return render(request, 'core/admin_dashboard.html', context)
# ==========================================
# COMPOST DASHBOARD (VIEW ONLY BY DEFAULT)
# ==========================================
# 1. VIEW ONLY: മുകളിലെ "Compost Batches" ബട്ടൺ വഴി വരുമ്പോൾ (Create Form ഒരിക്കലും വരില്ല)
@login_required(login_url='login')

def compost_dashboard(request):
    if not request.user.is_superuser and hasattr(request.user, 'profile') and request.user.profile.role == 'buyer':
        return redirect('waste_exchange')
    if request.method == 'POST' and request.POST.get('action') == 'add_log':
        batch_id = request.POST.get('batch_id')
        note = request.POST.get('note', '').strip()
        temp_level = request.POST.get('temp_level', 'warm')
        moisture_level = request.POST.get('moisture_level', 'moist')

        # Radio button choices -> Backend numeric values
        temp_map = {'cool': 28.0, 'warm': 42.0, 'hot': 58.0}
        moist_map = {'dry': 30.0, 'moist': 55.0, 'wet': 75.0}

        try:
            batch = CompostBatch.objects.get(id=batch_id, user=request.user)
            CompostObservation.objects.create(
                batch=batch,
                note=note,
                manual_temp=temp_map.get(temp_level, 42.0),
                manual_moisture=moist_map.get(moisture_level, 55.0),
            )
            messages.success(request, 'Progress log added successfully! (പ്രോഗ്രസ് ലോഗ് ചേർത്തു!)')
        except Exception as e:
            messages.error(request, f'Could not add progress log: {e}')
        return redirect('compost_dashboard')

    batches = CompostBatch.objects.filter(user=request.user).order_by('-id')
    observations = (
        CompostObservation.objects.select_related('batch')
        .filter(batch__user=request.user)
        .order_by('-id')
    )
    return render(request, 'core/compost_dashboard.html', {
        'show_create_form': False,
        'batches': batches,
        'observations': observations,
    })

# 2. CREATE ONLY: Home-ൽ ഫോട്ടോ അനലൈസ് ചെയ്ത് "Create Compost Batch →" ക്ലിക്ക് ചെയ്യുമ്പോൾ മാത്രം
@login_required(login_url='login')

def create_compost_batch(request):
    if not request.user.is_superuser and hasattr(request.user, 'profile') and request.user.profile.role == 'buyer':
        return redirect('waste_exchange')
    waste_type = request.GET.get('waste_type', '').strip()
    temp = request.GET.get('temp', '').strip()
    moisture = request.GET.get('moisture', '').strip()
    days = request.GET.get('days', '').strip()

    if request.method == 'POST':
        b_waste_type = request.POST.get('waste_type', waste_type).strip()
        quantity = request.POST.get('quantity', '0').strip()
        method = request.POST.get('method', 'aerobic').strip()
        start_date = request.POST.get('start_date', '').strip()
        try:
            CompostBatch.objects.create(
                user=request.user,
                waste_type=b_waste_type,
                quantity_kg=float(quantity or 0),
                method=method,
                start_date=start_date,
            )
            messages.success(request, 'Compost batch created successfully! (കമ്പോസ്റ്റ് ബാച്ച് വിജയകരമായി ആരംഭിച്ചു!)')
            return redirect('compost_dashboard')
        except Exception as e:
            messages.error(request, f'Could not save batch: {e}')

    return render(request, 'core/create_compost_batch.html', {
    'waste_type': waste_type,
    'temp': temp,
    'moisture': moisture,
    'days': days,
    })
@login_required(login_url='login')
def history(request):
    is_admin = request.user.is_superuser or (hasattr(request, 'profile') and request.user.profile.role == 'admin')

    if is_admin:
        # അഡ്മിന് എല്ലാവരുടെയും ഹിസ്റ്ററി കാണാം
        analyses = WasteAnalysis.objects.all().order_by('-created_at')
        checks = CompostCheck.objects.all().order_by('-created_at')
        batches = CompostBatch.objects.all().order_by('-id')
        observations = CompostObservation.objects.select_related('batch').all().order_by('-id')
    else:
        # സാധാരണ യൂസർക്ക് (ഉദാ: മഹേഷിന്) സ്വന്തം ഹിസ്റ്ററി മാത്രം കാണാം
        analyses = WasteAnalysis.objects.filter(user=request.user).order_by('-created_at')
        checks = CompostCheck.objects.none()
        batches = CompostBatch.objects.filter(user=request.user).order_by('-id')
        observations = (
            CompostObservation.objects.select_related('batch')
            .filter(batch__user=request.user)
            .order_by('-id')
        )

    return render(request, 'core/history.html', {
        'analyses': analyses,
        'checks': checks,
        'batches': batches,
        'observations': observations,
    })
def welcome_view(request):
    return render(request, 'core/welcome.html')

def waste_passport(request, passport_id):
    batch = get_object_or_404(CompostBatch, passport_id=passport_id)
    observations = (
        batch.observations.all().order_by('observation_date')
        if hasattr(batch, 'observations')
        else CompostObservation.objects.filter(batch=batch).order_by('observation_date')
    )
    return render(request, 'core/waste_passport.html', {
        'batch': batch,
        'observations': observations,
    })

def waste_passport_qr(request, passport_id):
    batch = get_object_or_404(CompostBatch, passport_id=passport_id)
    passport_url = request.build_absolute_uri(
        reverse('waste_passport', args=[batch.passport_id])
    )
    img = qrcode.make(passport_url)
    buffer = io.BytesIO()
    img.save(buffer, format='PNG')
    return HttpResponse(buffer.getvalue(), content_type='image/png')

def waste_passport_pdf(request, passport_id):
    batch = get_object_or_404(CompostBatch, passport_id=passport_id)
    observations = CompostObservation.objects.filter(batch=batch).order_by('observation_date')
    response = HttpResponse(content_type='application/pdf')
    response['Content-Disposition'] = f'attachment; filename="passport_{batch.passport_id}.pdf"'

    p = canvas.Canvas(response, pagesize=letter)
    y = 750

    p.setFont("Helvetica-Bold", 16)
    p.drawString(50, y, f"AgriCycle Digital Waste Passport")
    y -= 25
    p.setFont("Helvetica", 11)
    p.drawString(50, y, f"Passport ID: {batch.passport_id}")
    y -= 18
    p.drawString(50, y, f"Waste Category: {batch.waste_type}")
    y -= 18
    p.drawString(50, y, f"Input Quantity: {batch.quantity_kg} kg")
    y -= 18
    p.drawString(50, y, f"Processing Method: {batch.processing_method}")
    y -= 18
    p.drawString(50, y, f"Start Date: {batch.start_date}  |  Duration: Day {batch.days_elapsed}")
    y -= 18
    output_text = f"{batch.final_output_kg} kg" if batch.final_output_kg else "In Progress"
    p.drawString(50, y, f"Final Output: {output_text}")
    y -= 30

    p.setFont("Helvetica-Bold", 13)
    p.drawString(50, y, "Processing History:")
    y -= 20
    p.setFont("Helvetica", 10)
    for obs in observations:
        line = f"- {obs.observation_date} | Temp: {obs.manual_temp or '-'}C | Moisture: {obs.manual_moisture or '-'}% | Note: {obs.note or '-'}"
        p.drawString(55, y, line[:95])
        y -= 16
        if y < 60:
            p.showPage()
            y = 750

    p.showPage()
    p.save()
    return response

@login_required(login_url='login')
def waste_exchange(request):
    listings = WasteListing.objects.select_related('seller').all().order_by('-created_at')

    query = request.GET.get('q', '').strip()
    category = request.GET.get('category', '').strip()
    status = request.GET.get('status', 'Available').strip()

    if query:
        listings = listings.filter(location__icontains=query) | listings.filter(description__icontains=query) | listings.filter(condition__icontains=query)
    if category:
        listings = listings.filter(category=category)
    if status:
        listings = listings.filter(status=status)

    context = {
        'listings': listings,
        'categories': WasteListing.CATEGORY_CHOICES,
        'selected_q': query,
        'selected_category': category,
        'selected_status': status,
    }
    return render(request, 'core/waste_exchange.html', context)


@login_required(login_url='login')
def create_waste_listing(request):
    if request.method == 'POST':
        try:
            WasteListing.objects.create(
                seller=request.user,
                category=request.POST.get('category'),
                quantity_kg=float(request.POST.get('quantity_kg')),
                location=request.POST.get('location', '').strip(),
                condition=request.POST.get('condition', '').strip(),
                expected_price=request.POST.get('expected_price'),
                image=request.FILES.get('image'),
                description=request.POST.get('description', '').strip(),
            )
            messages.success(request, 'Waste listing published successfully!')
            return redirect('waste_exchange')
        except Exception as e:
            messages.error(request, f'Could not publish listing: {e}')

    return render(request, 'core/create_waste_listing.html', {
        'categories': WasteListing.CATEGORY_CHOICES
    })


@login_required(login_url='login')
def waste_listing_detail(request, listing_id):
    listing = get_object_or_404(WasteListing.objects.select_related('seller'), id=listing_id)
    enquiries = listing.enquiries.select_related('buyer').all().order_by('-created_at') if request.user == listing.seller else None
    my_enquiries = listing.enquiries.filter(buyer=request.user).order_by('-created_at') if request.user != listing.seller else None
    if request.method == 'POST':
        action = request.POST.get('action')
        if action == 'mark_sold' and request.user == listing.seller:
            listing.status = 'Sold'
            listing.save()
            messages.success(request, 'Listing marked as Sold.')
            return redirect('waste_listing_detail', listing_id=listing.id)

        message_text = request.POST.get('message', '').strip()
        contact_info = request.POST.get('contact_info', '').strip()
        if message_text and contact_info and request.user != listing.seller:
            WasteEnquiry.objects.create(
                listing=listing,
                buyer=request.user,
                message=message_text,
                contact_info=contact_info,
            )
            messages.success(request, 'Enquiry sent to the seller!')
            return redirect('waste_listing_detail', listing_id=listing.id)
        else:
            messages.error(request, 'Please fill in both message and contact info.')

    return render(request, 'core/waste_listing_detail.html', {
        'listing': listing,
        'enquiries': enquiries,
        'my_enquiries': my_enquiries,
    })