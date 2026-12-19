use three_d::*;
use crate::constellation::Constellation;
use crate::kepler::Kepler;
use crate::constants::{Float, PI, R_EARTH_KM, 
    EARTH_ROT_VEL_RAD_S};

fn build_instances(pts_m: &[[Float; 3]], radius_km: Float) -> Instances {
    Instances {
        transformations: pts_m
            .iter()
            .map(|p| {
                Mat4::from_translation(vec3(
                    (p[0] / 1e3) as f32,
                    (p[1] / 1e3) as f32,
                    (p[2] / 1e3) as f32,
                )) * Mat4::from_scale(radius_km as f32)
            })
            .collect(),
        ..Default::default()
    }
}

fn create_earth_mesh(radius_km: Float, stacks: usize, slices: usize) -> CpuMesh {
    let mut positions = Vec::with_capacity((stacks + 1) * (slices + 1));
    let mut normals = Vec::with_capacity((stacks + 1) * (slices + 1));
    let mut uvs = Vec::with_capacity((stacks + 1) * (slices + 1));
    let mut indices = Vec::with_capacity(stacks * slices * 6);

    for i in 0..=stacks {
        let v = (i as f32) / (stacks as f32);
        let phi = v * (PI as f32); // 0 (North Pole +Z) to PI (South Pole -Z)
        let sin_phi = phi.sin();
        let cos_phi = phi.cos();

        for j in 0..=slices {
            let u = (j as f32)  / (slices as f32);
            // Start at -PI so u=0.5 (Prime Meridian) points along +X
            let theta = (u - 0.5) * 2.0 * (PI as f32);

            let nx = sin_phi * theta.cos();
            let ny = sin_phi * theta.sin();
            let nz = cos_phi;

            
            positions.push(vec3(nx * (radius_km as f32), ny * (radius_km as f32), nz * (radius_km as f32)));
            normals.push(vec3(nx, ny, nz));
            uvs.push(vec2(u, v));
        }
    }

    let row_len = (slices + 1) as u32;
    for i in 0..stacks as u32 {
        for j in 0..slices as u32 {
            let a = i * row_len + j;
            let b = a + row_len;
            let c = b + 1;
            let d = a + 1;

            indices.extend_from_slice(&[a, b, d, b, c, d]);
        }
    }

    
    CpuMesh {
        positions: Positions::F32(positions),
        normals: Some(normals),
        uvs: Some(uvs),
        indices: Indices::U32(indices),
        ..Default::default()
    }
}


fn is_visible(gs_eci_km: Vec3, sat_pos: [Float; 3], sin_min_el: f32) -> bool {
    let sat_km = vec3(
        (sat_pos[0] / 1000.0) as f32,
        (sat_pos[1] / 1000.0) as f32,
        (sat_pos[2] / 1000.0) as f32,
    );
    let los = sat_km - gs_eci_km;
    let dist = los.magnitude();
    if dist < 1e-3 {
        return false;
    }
    let zenith = gs_eci_km.normalize();
    los.dot(zenith) / dist > sin_min_el
}


pub fn constellation_snapshot(base_constellation: Constellation, nr_sats: &[usize]) {
    let window = Window::new(WindowSettings {
        title: "Snapshot of orbit".to_string(),
        max_size: Some((1280, 960)),
        ..Default::default()
    })
    .unwrap();

    let context = window.gl();
    let mut gui = GUI::new(&context);

    let mut camera = Camera::new_perspective(
        window.viewport(),
        vec3(0.0, -24_000.0, 9_000.0), // position
        vec3(0.0, 0.0, 0.0),           // target (Earth center)
        vec3(0.0, 0.0, 1.0),           // up vector (Z-up for ECI)
        degrees(45.0),
        100.0,                         // near plane (km)
        200_000.0,                     // far plane (km)
    );
    let mut control = OrbitControl::new(camera.target(), 7_000.0, 100_000.0);


    let earth_cpu = create_earth_mesh(R_EARTH_KM, 64, 128);
    let earth_bytes = include_bytes!("resources/world.jpg");
    let mut loaded = three_d_asset::io::RawAssets::new();
    loaded.insert("world.jpg", earth_bytes.to_vec());

    let earth_material = PhysicalMaterial::new_opaque(
        &context,
        &CpuMaterial {
            albedo_texture: Some(loaded.deserialize("world.jpg").unwrap()),
            roughness: 0.85,
            metallic: 0.0,
            ..Default::default()
        },
    );

    let mut earth = Gm::new(Mesh::new(&context, &earth_cpu), earth_material);

    let sun = DirectionalLight::new(&context, 2.5, Srgba::WHITE, vec3(-1.0, -0.5, -0.2));
    let ambient = AmbientLight::new(&context, 0.25, Srgba::WHITE);

    // Get initial state
    let pos_m = match &base_constellation.pos {
        Some(pos) => pos.val.clone(),
        None => base_constellation.compute_states().val,
    };
    let initial_pts: Vec<[Float; 3]> = pos_m;

    let shell1_sz  = nr_sats[0];
    let shell2_sz  = nr_sats[1];
    let shell3_sz  = nr_sats[2];
    let total_sats = initial_pts.len();

    let s1 = shell1_sz;
    let s2 = s1 + shell2_sz;

    let mut shell1 = Gm::new(
        InstancedMesh::new(&context, &build_instances(&initial_pts[..s1], 35.0), &CpuMesh::sphere(8)),
        ColorMaterial { color: Srgba::new(0, 245, 212, 255), ..Default::default() },
    );
    let mut shell2 = Gm::new(
        InstancedMesh::new(&context, &build_instances(&initial_pts[s1..s2], 35.0), &CpuMesh::sphere(8)),
        ColorMaterial { color: Srgba::new(254, 228, 64, 255), ..Default::default() },
    );
    let mut shell3 = Gm::new(
        InstancedMesh::new(&context, &build_instances(&initial_pts[s2..], 35.0), &CpuMesh::sphere(8)),
        ColorMaterial { color: Srgba::new(241, 91, 181, 255), ..Default::default() },
    );
    
    let mut show_shell1 = true;
    let mut show_shell2 = true;
    let mut show_shell3 = true;

    let mut sim_minutes: f64 = 0.0;
    let mut prev_minutes: f64 = 0.0;
    let mut is_playing = false;
    let mut time_warp: f64 = 60.0;
    let mut smoothed_fps: f64 = 60.0;
    let tot_time_min: f64 = 1440.0;

    // Ground station test
    let mut lat_deg: f32 = 59.33;
    let mut lon_deg: f32 = 18.07;
    let mut min_elevation_deg: f32 = 25.0;
    let mut show_marker = false;

    let mut marker = Gm::new(
        Mesh::new(&context, &CpuMesh::sphere(12)),
        ColorMaterial {
            color: Srgba::new(255, 50, 50, 255),
            ..Default::default()
        },
    );

    // Testing visibility
    let mut visible_sats = Gm::new(
        InstancedMesh::new(&context, &Instances::default(), &CpuMesh::sphere(8)),
        ColorMaterial {
            color: Srgba::new(255, 40, 40, 255), // Red for visible satellites
            ..Default::default()
        },
    );

    let get_gs_eci = |lat_deg: f32, lon_deg: f32, earth_tf: &Mat4| -> Vec3 {
        let lat = lat_deg.to_radians();
        let lon = lon_deg.to_radians();
        let r = R_EARTH_KM as f32;
        let local = vec4(
            r * lat.cos() * lon.cos(),
            r * lat.cos() * lon.sin(),
            r * lat.sin(),
            1.0,
        );
        (*earth_tf * local).truncate()
    };

    let update_sat_meshes = move |pts: &[[Float; 3]],
                             show_marker: bool,
                             show_shells: [bool; 3],
                             gs_eci: Vec3,
                             sin_min_el: f32,
                             shell1: &mut Gm<InstancedMesh, ColorMaterial>,
                             shell2: &mut Gm<InstancedMesh, ColorMaterial>,
                             shell3: &mut Gm<InstancedMesh, ColorMaterial>,
                             visible_sats: &mut Gm<InstancedMesh, ColorMaterial>| {
        let mut vis_pts = Vec::new();
        let ranges = [0..s1, s1..s2, s2..pts.len()];
        let mut normal_pts = [Vec::new(), Vec::new(), Vec::new()];

        for (shell_idx, range) in ranges.into_iter().enumerate() {
            if !show_shells[shell_idx] {
                continue;
            }
            for &p in &pts[range] {
                if show_marker && is_visible(gs_eci, p, sin_min_el) {
                    vis_pts.push(p);
                } else {
                    normal_pts[shell_idx].push(p);
                }
            }
        }

        shell1.set_instances(&build_instances(&normal_pts[0], 35.0));
        shell2.set_instances(&build_instances(&normal_pts[1], 35.0));
        shell3.set_instances(&build_instances(&normal_pts[2], 35.0));
        visible_sats.set_instances(&build_instances(&vis_pts, 45.0));
    };

    let mut stepped = base_constellation.clone();

    window.render_loop(move | mut frame_input| {
        if frame_input.elapsed_time > 0.0 {
            let instant_fps = 1000.0 / frame_input.elapsed_time;
            smoothed_fps = 0.9 * smoothed_fps + 0.1 * instant_fps;
        };
        
        gui.update(
            &mut frame_input.events,
            frame_input.accumulated_time,
            frame_input.viewport,
            frame_input.device_pixel_ratio,

            |gui_context| {
                egui::Window::new("Controls")
                .show(gui_context, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(format!("Satellites: {}", total_sats));
                        ui.separator();
                        ui.label(format!("FPS: {:.0}", smoothed_fps));
                    });
                    ui.checkbox(&mut show_shell1, format!("Shell 1 ({})", shell1_sz));
                    ui.checkbox(&mut show_shell2, format!("Shell 2 ({})", shell2_sz));
                    ui.checkbox(&mut show_shell3, format!("Shell 3 ({})", shell3_sz));

                    ui.separator();
                    ui.add(
                        egui::Slider::new(&mut sim_minutes, 0.0..=tot_time_min)
                        .text("Time (min)"),
                    );
                    ui.horizontal(|ui| {
                        if ui.button(if is_playing { "Pause" } else { "Played" }).clicked() {
                            is_playing = !is_playing;
                        }
                        if ui.button("Reset").clicked() {
                            sim_minutes = 0.0;
                            prev_minutes = 0.0;
                            is_playing = false;
                            stepped.phase.copy_from_slice(&base_constellation.phase);
                            stepped.pos = base_constellation.pos.clone();

                            earth.set_transformation(Mat4::identity());
                            let gs_eci = get_gs_eci(lat_deg, lon_deg, &earth.transformation());
                            update_sat_meshes(
                                &initial_pts,
                                show_marker,
                                [show_shell1, show_shell2, show_shell3],
                                gs_eci,
                                min_elevation_deg.to_radians().sin(),
                                &mut shell1,
                                &mut shell2,
                                &mut shell3,
                                &mut visible_sats,
                            );
                        }
                        ui.add(egui::DragValue::new(&mut time_warp).speed(50.0).prefix("Speed: ").suffix("x"));
                        if ui.button("1000x").clicked() { time_warp = 1000.0; }
                    });

                    ui.separator();
                    ui.label("Ground Point:");
                    ui.horizontal(|ui| {
                        ui.add(egui::DragValue::new(&mut lat_deg).range(-90.0..=90.0).speed(0.5).prefix("Lat: ").suffix("°"));
                        ui.add(egui::DragValue::new(&mut lon_deg).range(-180.0..=180.0).speed(0.5).prefix("Lon: ").suffix("°"));
                        let el_changed = ui
                            .add(
                                egui::DragValue::new(&mut min_elevation_deg)
                                    .range(0.0..=90.0)
                                    .speed(0.5)
                                    .prefix("Min El: ")
                                    .suffix("°"),
                            )
                            .changed();
                        
                        

                        let spawn_clicked = ui.button("Spawn").clicked();
                        if spawn_clicked {
                            show_marker = true;
                        }

                        if spawn_clicked || (show_marker && el_changed) {
                            show_marker = true;
                            let gs_eci = get_gs_eci(lat_deg, lon_deg, &earth.transformation());
                            let pts = stepped.pos.as_deref().unwrap_or(&initial_pts);
                            update_sat_meshes(
                                pts,
                                show_marker,
                                [show_shell1, show_shell2, show_shell3],
                                gs_eci,
                                min_elevation_deg.to_radians().sin(),
                                &mut shell1,
                                &mut shell2,
                                &mut shell3,
                                &mut visible_sats,
                            );
                        }
                    });
                    if show_marker {
                        ui.horizontal(|ui| {

                            ui.label(format!(
                                "Active: {:.2}°, {:.2}° (El ≥ {:.1}°)",
                                lat_deg, lon_deg, min_elevation_deg
                            ));
                            if ui.small_button("×").clicked() {
                            show_marker = false;
                            let gs_eci = get_gs_eci(lat_deg, lon_deg, &earth.transformation());
                            let pts = stepped.pos.as_deref().unwrap_or(&initial_pts);
                            update_sat_meshes(
                                pts,
                                show_marker,
                                [show_shell1, show_shell2, show_shell3],
                                gs_eci,
                                min_elevation_deg.to_radians().sin(),
                                &mut shell1,
                                &mut shell2,
                                &mut shell3,
                                &mut visible_sats,
                            );
                            }
                        });
                    }
                });
            },
        );

        if is_playing {
            let dts = (frame_input.elapsed_time / 1000.0) * time_warp;
            sim_minutes = (sim_minutes + dts / 60.0) % tot_time_min;
        }

        let delta_min = sim_minutes - prev_minutes;
        if delta_min.abs() > 1e-6 {
            stepped.kepler_step((delta_min * 60.0) as Float, 10, true);
            let pts = stepped.pos.as_deref().unwrap();

            // shell1.set_instances(&build_instances(&pts[..s1], 35.0));
            // shell2.set_instances(&build_instances(&pts[s1..s2], 35.0));
            // shell3.set_instances(&build_instances(&pts[s2..], 35.0));

            let sim_seconds = (sim_minutes * 60.0) as f32;
            let angle = Rad((EARTH_ROT_VEL_RAD_S as f32) * sim_seconds);
            earth.set_transformation(Mat4::from_angle_z(angle));

            let gs_eci = get_gs_eci(lat_deg, lon_deg, &earth.transformation());
            update_sat_meshes(
                pts,
                show_marker,
                [show_shell1, show_shell2, show_shell3],
                gs_eci,
                min_elevation_deg.to_radians().sin(),
                &mut shell1,
                &mut shell2,
                &mut shell3,
                &mut visible_sats,
            );

            prev_minutes = sim_minutes;
        }

        if show_marker {
            let lat = lat_deg.to_radians();
            let lon = lon_deg.to_radians();
            let r = R_EARTH_KM as f32;

            let local_pos = vec3(
                r * lat.cos() * lon.cos(),
                r * lat.cos() * lon.sin(),
                r * lat.sin(),
            );

            let transform = earth.transformation()
                * Mat4::from_translation(local_pos)
                * Mat4::from_scale(80.0);

            marker.set_transformation(transform);
        }


        camera.set_viewport(frame_input.viewport);
        control.handle_events(&mut camera, &mut frame_input.events);


        let mut objects: Vec<&dyn Object> = vec![&earth];
        if show_marker { 
            objects.push(&marker);
            objects.push(&visible_sats);

        }
        if show_shell1 { objects.push(&shell1); }
        if show_shell2 { objects.push(&shell2); }
        if show_shell3 { objects.push(&shell3); }

        frame_input
            .screen()
            .clear(ClearState::color_and_depth(0.0, 0.0, 0.0, 1.0, 1.0))
            .render(
                &camera,
                objects,
                &[&sun, &ambient],
            )
            .write(|| gui.render())
            .unwrap();

        FrameOutput::default()
    });
}
