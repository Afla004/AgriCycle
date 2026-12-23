from django.urls import path
from . import views

urlpatterns = [
    # Module 6: Authentication & User Management (ആദ്യം Register -> പിന്നെ Login -> പിന്നെ Home)
    path('', views.register_view, name='register'),
    path('login/', views.login_view, name='login'),
    path('logout/', views.logout_view, name='logout'),
    path('profile/', views.profile_view, name='profile'),
    path('admin-dashboard/', views.admin_dashboard, name='admin_dashboard'),

    # Core App Pages (ലോഗിൻ ചെയ്ത ശേഷം മാത്രം പ്രവേശിക്കാൻ)
    path('home/', views.home, name='home'),
    path('compost/', views.compost_dashboard, name='compost_dashboard'),
    path('compost/create/', views.create_compost_batch, name='create_compost_batch'),
    path('history/', views.history, name='history'),
    path('', views.welcome_view, name='welcome'),
    path('home/', views.home, name='home'),
    path('passport/<str:passport_id>/', views.waste_passport, name='waste_passport'),
    path('passport/<str:passport_id>/qr/', views.waste_passport_qr, name='waste_passport_qr'),
    path('passport/<str:passport_id>/pdf/', views.waste_passport_pdf, name='waste_passport_pdf'),
    path('exchange/', views.waste_exchange, name='waste_exchange'),
    path('exchange/new/', views.create_waste_listing, name='create_waste_listing'),
    path('exchange/<int:listing_id>/', views.waste_listing_detail, name='waste_listing_detail'),
]