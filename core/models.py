from django.db import models
from django.utils import timezone
from django.contrib.auth.models import User
import uuid

class WasteAnalysis(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True, blank=True)
    waste_type = models.CharField(max_length=150)
    confidence = models.FloatField()
    condition = models.CharField(max_length=100)
    temperature = models.FloatField()
    moisture = models.FloatField()
    days = models.IntegerField()
    recommendation = models.TextField()
    image_url = models.CharField(max_length=300, blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.waste_type} - {self.condition} ({self.created_at.strftime('%Y-%m-%d %H:%M')})"


class CompostCheck(models.Model):
    temperature = models.FloatField()
    moisture = models.FloatField()
    days = models.IntegerField()
    stage = models.CharField(max_length=150)
    status = models.CharField(max_length=150)
    advice = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Day {self.days} - {self.status} ({self.created_at.strftime('%Y-%m-%d %H:%M')})"


# --- MODULE 3: Software-Based Compost Batch Management ---
class CompostBatch(models.Model):
    METHOD_CHOICES = [
        ('aerobic', 'Aerobic / Pile Composting (വായുസഞ്ചാരമുള്ള രീതി)'),
        ('vermi', 'Vermicomposting (മണ്ണിര കമ്പോസ്റ്റ്)'),
        ('pit', 'Pit Composting (കുഴി കമ്പോസ്റ്റ്)'),
        ('bin', 'Bin / Drum Composting (ബിൻ / ഡ്രം കമ്പോസ്റ്റ്)'),
    ]

    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True, blank=True)
    waste_type = models.CharField(max_length=150)
    quantity_kg = models.FloatField(help_text="Quantity in kg")
    method = models.CharField(max_length=50, choices=METHOD_CHOICES, default='aerobic')
    start_date = models.DateField(default=timezone.now)
    created_at = models.DateTimeField(auto_now_add=True)
    passport_id = models.CharField(max_length=30, unique=True, blank=True, null=True)
    processing_method = models.CharField(max_length=100, default='Aerobic Composting')
    final_output_kg = models.FloatField(blank=True, null=True)

    def save(self, *args, **kwargs):
        if not self.passport_id:
            if hasattr(self.start_date, 'year'):
                year = self.start_date.year
            elif isinstance(self.start_date, str) and len(self.start_date) >= 4:
                year = self.start_date[:4]
            else:
                year = 2026
            self.passport_id = f"AGRI-{year}-{uuid.uuid4().hex[:6].upper()}"
        super().save(*args, **kwargs)

    def days_elapsed(self):
        delta = timezone.now().date() - self.start_date
        return max(0, delta.days)

    def estimated_stage(self):
        d = self.days_elapsed()
        if d <= 7:
            return {
                'stage': 'Initial / Mesophilic Phase (തുടക്ക ഘട്ടം)',
                'status': 'Starting',
                'badge': 'bg-info text-dark',
                'progress': min(100, int((d / 45) * 100)),
                'guidance': 'Ensure proper layering of green (wet) and brown (dry) waste. Keep lightly moist.'
            }
        elif 8 <= d <= 21:
            return {
                'stage': 'Active / Thermophilic Phase (സജീവ ഘട്ടം)',
                'status': 'Active Decomposition',
                'badge': 'bg-warning text-dark',
                'progress': min(100, int((d / 45) * 100)),
                'guidance': 'Turn the pile every 3–5 days for aeration. Do not let it dry out completely.'
            }
        elif 22 <= d <= 40:
            return {
                'stage': 'Cooling / Transition Phase (തണുക്കുന്ന ഘട്ടം)',
                'status': 'Maturing',
                'badge': 'bg-secondary',
                'progress': min(100, int((d / 45) * 100)),
                'guidance': 'Material should start turning dark brown and crumbly. Reduce turning frequency.'
            }
        else:
            return {
                'stage': 'Curing / Mature Phase (പാകമായ ഘട്ടം - Estimate)',
                'status': 'Estimated Ready',
                'badge': 'bg-success',
                'progress': 100,
                'guidance': 'Check for earthy smell and dark color. This is an estimate, not a certified lab result.'
            }

    def __str__(self):
        return f"{self.waste_type} ({self.quantity_kg} kg) - {self.start_date}"


class CompostObservation(models.Model):
    batch = models.ForeignKey(CompostBatch, on_delete=models.CASCADE, related_name='observations')
    observation_date = models.DateField(default=timezone.now)
    note = models.TextField(help_text="Farmer observation (color, smell, texture, turning done, etc.)")
    manual_temp = models.FloatField(blank=True, null=True, help_text="Optional manual temperature (°C)")
    manual_moisture = models.FloatField(blank=True, null=True, help_text="Optional manual moisture (%)")
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Log for Batch #{self.batch.id} on {self.observation_date}"


class UserProfile(models.Model):
    ROLE_CHOICES = [
        ('farmer', 'Farmer (കർഷകൻ)'),
        ('buyer', 'Buyer (വാങ്ങുന്നയാൾ)'),
        ('admin', 'Admin (അഡ്മിൻ)'),
    ]

    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name='profile')
    role = models.CharField(max_length=20, choices=ROLE_CHOICES, default='farmer')
    phone = models.CharField(max_length=15, blank=True, null=True)
    location = models.CharField(max_length=150, blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.user.username} - {self.role}"

class WasteListing(models.Model):
    CATEGORY_CHOICES = [
        ('banana_pseudostem', 'Banana Pseudostem'),
        ('coconut_husk', 'Coconut Husk'),
        ('rice_straw', 'Rice Straw'),
        ('sugarcane_bagasse', 'Sugarcane Bagasse'),
        ('other', 'Other Agricultural Waste'),
    ]
    STATUS_CHOICES = [
        ('Available', 'Available'),
        ('Sold', 'Sold'),
    ]

    seller = models.ForeignKey(User, on_delete=models.CASCADE, related_name='waste_listings')
    category = models.CharField(max_length=50, choices=CATEGORY_CHOICES)
    quantity_kg = models.FloatField()
    location = models.CharField(max_length=150)
    condition = models.CharField(max_length=100)  # e.g., Fresh, Dry, Shredded
    expected_price = models.DecimalField(max_digits=10, decimal_places=2, help_text="Price in INR")
    description = models.TextField(blank=True, null=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='Available')
    created_at = models.DateTimeField(auto_now_add=True)
    image = models.ImageField(upload_to='waste_exchange/', blank=True, null=True)
    def __str__(self):
        return f"{self.category} - {self.quantity_kg} kg ({self.location})"


class WasteEnquiry(models.Model):
    listing = models.ForeignKey(WasteListing, on_delete=models.CASCADE, related_name='enquiries')
    buyer = models.ForeignKey(User, on_delete=models.CASCADE, related_name='sent_enquiries')
    message = models.TextField()
    contact_info = models.CharField(max_length=150)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Enquiry by {self.buyer.username} on {self.listing.id}"