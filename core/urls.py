from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('compost/', views.compost_monitor, name='compost_monitor'),
]