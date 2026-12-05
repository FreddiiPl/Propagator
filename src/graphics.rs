use three_d::*;
use crate::constellation::Constellation;
use crate::integrators::{kepler_step};
use crate::constants::{Float, PI, R_EARTH_KM};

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

    let earth = Gm::new(Mesh::new(&context, &earth_cpu), earth_material);

    let sun = DirectionalLight::new(&context, 2.5, Srgba::WHITE, vec3(-1.0, -0.5, -0.2));
    let ambient = AmbientLight::new(&context, 0.25, Srgba::WHITE);

    // Get initial state
    let pos_m = match &base_constellation.pos {
        Some(pos) => pos.val.clone(),
        None => base_constellation.compute_states().0.val,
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
                        egui::Slider::new(&mut sim_minutes, 0.0..=144.0)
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
                            stepped.vel = base_constellation.vel.clone();
                        }
                        ui.add(egui::DragValue::new(&mut time_warp).speed(5.0).prefix("Speed: ").suffix("x"));
                    });
                });
            },
        );

        if is_playing {
            let dts = (frame_input.elapsed_time / 1000.0) * time_warp;
            sim_minutes = (sim_minutes + dts / 60.0) % 1440.0;
        }

        let delta_min = sim_minutes - prev_minutes;
        if delta_min.abs() > 1e-6 {
            kepler_step(&mut stepped, (delta_min * 60.0) as Float);
            let pts = stepped.pos.as_deref().unwrap();

            shell1.set_instances(&build_instances(&pts[..s1], 35.0));
            shell2.set_instances(&build_instances(&pts[s1..s2], 35.0));
            shell3.set_instances(&build_instances(&pts[s2..], 35.0));

            prev_minutes = sim_minutes;
        }


        camera.set_viewport(frame_input.viewport);
        control.handle_events(&mut camera, &mut frame_input.events);


        let mut objects: Vec<&dyn Object> = vec![&earth];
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
