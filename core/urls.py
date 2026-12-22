from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('compost/', views.compost_monitor, name='compost_monitor'),
    path('get-sensor-data/', views.get_real_sensor_data, name='get_sensor_data'),
]